"""Microphone capture, speech recognition, and pronunciation routing for Gigi.

This module is the robot's hearing component. It captures mono microphone audio,
detects speech, submits buffered speech to the selected recognition backend, and
stores recognized utterances for the rest of the interaction framework. Captured
16 kHz audio can also be retrieved for downstream speaker recognition.

Backends:
    * ``whisper`` (default): faster-whisper on the CPU, or SenseVoiceSmall-RKNN2
      when NPU transcription is enabled and the RKNN dependencies are available.
    * ``sr``: speech_recognition microphone capture and PocketSphinx recognition.
    * ``vosk``: streaming recognition with optional phrase-constrained grammars.

Hardware and dependencies:
    ``sounddevice`` uses PortAudio to capture 48 kHz, mono, signed 16-bit audio.
    USB input devices are preferred; the system default input is the fallback.
    WebRTC VAD classifies complete 30 ms frames at 16 kHz. SciPy's polyphase FIR
    resampler converts between sample rates, with Fourier and interpolation
    fallbacks when necessary (BUG-261009-08).

    On Rockchip systems such as the RK3588, ``rknnlite`` executes the static
    SenseVoice model on the NPU. ``kaldi_native_fbank`` produces 80-bin log-Mel
    features, which are stacked and normalized before inference. The RKNN model,
    CMVN statistics, embeddings, and SentencePiece vocabulary must be available
    in ``gigi.core.config.RESOURCES_DIR``. The CPU path uses faster-whisper and
    the framework's WhisperAudioProcessor for buffering and preprocessing.

    Pronunciation mode can constrain recognition with Vosk or retain the
    standard ASR path when the real CitrinetGOP NPU assessor is available
    (BUG-261007-03). Assessment itself belongs to the pronunciation component;
    this module supplies recognized text and captured audio.

Design:
    Audio callbacks perform buffering and VAD, not model inference. A queue
    transfers speech chunks to a listening loop, keeping microphone capture
    separate from slower transcription. Word overlap removal prevents repeated
    text at chunk boundaries, and a repetition guard rejects obvious recognition
    hallucinations. Thread factories wrap listening loops for integration with
    the robot's face/status feedback and stop events.

    Optional packages are imported defensively where supported, but constructing
    a backend still requires its runtime dependencies and model assets. A Hearing
    instance is intended to have one active listening session at a time.

Example:
    >>> hearing = Hearing(verbose=True)  # Requires installed audio/ASR backends.
    >>> hearing.run_hearing()            # Blocks until the listening session ends.
    >>> print(hearing.texts)
"""

from __future__ import annotations

import os
import platform
import math
from typing import Any, Callable

try:
    import sounddevice as sd
except ImportError:
    sd = None
import threading
import json

try:
    import webrtcvad
except ImportError:
    webrtcvad = None
import numpy as np

from gigi.core.config import RESOURCES_DIR

# --- Audio and recognition configuration -------------------------------------

# Capture at the microphone's native rate; VAD and neural recognition consume
# 16 kHz audio. Integer PCM amplitudes and normalized floating-point amplitudes
# are kept distinct at the boundaries between capture, VAD, and inference.
INPUT_SAMPLE_RATE = 48000
TARGET_SAMPLE_RATE = 16000
CHUNK_DURATION = 5
SILENCE_THRESHOLD = 0.02
SILENCE_DURATION = 3.5

# Faster-whisper decoding controls: avoid conditioning independent chunks on
# previous text, and discourage silence-induced repetition.
NO_SPEECH_THRESHOLD = 0.7
VAD_FILTER = True
REPETITION_PENALTY = 1.3
BEAM_SIZE = 2
BEST_OF = 2


# --- Shared audio conversion -------------------------------------------------

def resample_audio(audio_data: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Convert a mono PCM array between sample rates.

    Polyphase FIR filtering is preferred because it filters before decimation,
    reducing aliasing. Filtering uses floating-point samples rather than integer
    PCM, preserving the resampling fix tracked as BUG-261009-08. The rational
    conversion factors are reduced by their greatest common divisor.

    If polyphase resampling fails, SciPy's Fourier resampler is attempted. If
    SciPy is unavailable or fails, linear interpolation is the final fallback.
    Fallback output lengths use the truncated rate ratio; polyphase output may
    instead round that ratio upward.

    Args:
        audio_data: One-dimensional PCM sample array. Samples are expected to
            be finite and within the signed 16-bit amplitude range.
        orig_sr: Positive integer input sample rate in Hz.
        target_sr: Positive integer output sample rate in Hz.

    Returns:
        Resampled signed 16-bit PCM. If the rates are equal, the original array
        is returned unchanged, including its dtype and identity. Empty input
        with differing rates is returned as an empty signed 16-bit array.

    Raises:
        ValueError: If either sample rate is nonpositive.
        TypeError: If sample rates are not integers accepted by ``math.gcd``,
            or the input does not support the required array operations.

    Example:
        >>> pcm = np.zeros(48000, dtype=np.int16)
        >>> resample_audio(pcm, 48000, 16000).shape
        (16000,)
    """
    gcd = math.gcd(orig_sr, target_sr)
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError("Sample rates must be positive integers.")
    if orig_sr == target_sr:
        return audio_data
    if len(audio_data) == 0:
        return audio_data.astype(np.int16)

    up = target_sr // gcd
    down = orig_sr // gcd
    num_samples = int(len(audio_data) * target_sr / orig_sr)
    try:
        from scipy import signal
        try:
            # Polyphase filtering requires floating-point samples. Passing
            # integer PCM directly can lose the filter's numerical precision.
            resampled = signal.resample_poly(audio_data.astype(np.float64), up, down)
        except Exception:
            if num_samples == 0:
                return np.empty(0, dtype=np.int16)
            resampled = signal.resample(audio_data, num_samples)
        return np.clip(
            np.nan_to_num(resampled, nan=0.0), -32768, 32767
        ).astype(np.int16)
    except Exception:
        if num_samples == 0:
            return np.empty(0, dtype=np.int16)
        # Dependency-light fallback. Unlike FIR filtering, interpolation does
        # not provide an explicit anti-aliasing filter before downsampling.
        indices = np.linspace(0, len(audio_data) - 1, num_samples)
        resampled = np.interp(indices, np.arange(len(audio_data)), audio_data)
        return np.clip(
            np.nan_to_num(resampled, nan=0.0), -32768, 32767
        ).astype(np.int16)


# Keep the optional JAX import for environments that supply it.

language_models = None

# --- Backend selection and optional NPU support -------------------------------

IS_WINDOWS = platform.system() == "Windows"
IS_RKNN_PLATFORM = (
    platform.system() == "Linux"
    and platform.machine() in ("aarch64", "armv7l")
)

# Backend selection remains a module-level setting. NPU use is additionally
# controlled by the framework configuration and dependency availability.
HEARING_OPTION = "whisper"  # "whisper" | "sr" | "vosk"

if HEARING_OPTION == "sr":
    import speech_recognition as sr

elif HEARING_OPTION == "whisper":
    import queue
    import time

    _rknn_available = False
    _resources_dir = str(RESOURCES_DIR)
    RKNN_MODEL_PATH = os.path.join(_resources_dir, "sense-voice-encoder.rknn")
    SPEECH_SCALE = 1.0

    try:
        import logging
        # RKNN imports can modify logging level mappings. Restore existing
        # entries so framework logging retains its established level names.
        _orig_nameToLevel = dict(logging._nameToLevel)
        _orig_levelToName = dict(logging._levelToName)
        try:
            from rknnlite.api import RKNNLite
        finally:
            logging._nameToLevel.clear()
            logging._nameToLevel.update(_orig_nameToLevel)
            logging._levelToName.clear()
            logging._levelToName.update(_orig_levelToName)
        import kaldi_native_fbank as knf
        _rknn_available = True
    except ImportError:
        _rknn_available = False

    class SenseVoiceRKNNTranscriber:
        """Adapt SenseVoiceSmall-RKNN2 to the hearing transcription interface.

        The Rockchip NPU receives a static ``(1, 171, 560)`` feature tensor.
        Kaldi filterbanks are stacked using low-frame-rate (LFR) processing,
        normalized using model CMVN statistics, and prefixed with four query
        embeddings. Output logits are decoded with CTC-style blank removal and
        consecutive-token collapse, followed by SentencePiece decoding.

        This adapter does not open a microphone or resample audio. Callers supply
        normalized, mono, 16 kHz samples. Its current text cleanup intentionally
        retains only ASCII characters, even when a non-English language query
        is selected.

        Attributes:
            rknn: Loaded RKNNLite model/runtime.
            cmvn: Two-row array of additive shifts and multiplicative scales.
            embedding: Model query embedding table loaded from disk.
        """

        def __init__(self, model_path: str | os.PathLike[str] = RKNN_MODEL_PATH) -> None:
            """Load the NPU model, normalization statistics, and embeddings.

            Args:
                model_path: Path to the compiled SenseVoice RKNN model.

            Raises:
                ImportError: If RKNNLite is not installed.
                RuntimeError: If RKNN model loading or runtime initialization
                    returns a nonzero status.
                OSError: If a required model asset cannot be read.
                ValueError: If normalization or embedding data are invalid.
            """
            import logging
            _orig_nameToLevel = dict(logging._nameToLevel)
            _orig_levelToName = dict(logging._levelToName)
            try:
                from rknnlite.api import RKNNLite
            finally:
                logging._nameToLevel.clear()
                logging._nameToLevel.update(_orig_nameToLevel)
                logging._levelToName.clear()
                logging._levelToName.update(_orig_levelToName)
            self.rknn = RKNNLite()
            try:
                ret = self.rknn.load_rknn(model_path)
                if ret != 0:
                    raise RuntimeError(f"Failed to load RKNN model from {model_path} (code {ret})")
                ret = self.rknn.init_runtime()
                if ret != 0:
                    raise RuntimeError(f"Failed to init RKNN runtime (code {ret})")
                print(f"[Hearing] SenseVoiceSmall-RKNN2 loaded from {model_path}")

                cmvn_path = os.path.join(_resources_dir, "am.mvn")
                self.cmvn = self.load_cmvn(cmvn_path)

                embedding_path = os.path.join(_resources_dir, "embedding.npy")
                self.embedding = np.load(embedding_path)

                bpe_path = os.path.join(
                    str(RESOURCES_DIR), "chn_jpn_yue_eng_ko_spectok.bpe.model"
                )
                if not os.path.isfile(bpe_path):
                    raise FileNotFoundError(f"SentencePiece model not found: {bpe_path}")
                import sentencepiece as spm
                self.sp = spm.SentencePieceProcessor()
                if not self.sp.Load(bpe_path):
                    raise ValueError(f"Failed to load SentencePiece model: {bpe_path}")
            except Exception:
                try:
                    self.rknn.release()
                except Exception:
                    pass
                raise

        def load_cmvn(self, cmvn_file: str) -> np.ndarray:
            """Read Kaldi-format additive and multiplicative CMVN statistics.

            The model's text file places numerical vectors immediately after
            ``<AddShift>`` and ``<Rescale>`` markers. Header tokens and the final
            closing token are excluded from each vector.

            Args:
                cmvn_file: Path to the model's ``am.mvn`` file.

            Returns:
                Float64 array with additive shifts in row zero and scales in
                row one. These values are applied as ``(features + shift) *
                scale``; they are not raw means and variances.

            Raises:
                OSError: If the file cannot be read.
                IndexError: If a marker has no valid following line.
                ValueError: If vectors are nonnumeric or incompatible in shape.
            """
            with open(cmvn_file, "r", encoding="utf-8") as f:
                lines = f.readlines()
            means_list = []
            vars_list = []
            for i in range(len(lines)):
                line_item = lines[i].split()
                if len(line_item) == 0:
                    continue
                if line_item[0] == "<AddShift>":
                    line_item = lines[i + 1].split()
                    if line_item[0] == "<LearnRateCoef>":
                        add_shift_line = line_item[3 : (len(line_item) - 1)]
                        means_list = list(add_shift_line)
                elif line_item[0] == "<Rescale>":
                    line_item = lines[i + 1].split()
                    if line_item[0] == "<LearnRateCoef>":
                        rescale_line = line_item[3 : (len(line_item) - 1)]
                        vars_list = list(rescale_line)
            means = np.array(means_list).astype(np.float64)
            vars = np.array(vars_list).astype(np.float64)
            return np.array([means, vars])

        def apply_lfr(
            self, inputs: np.ndarray, lfr_m: int = 7, lfr_n: int = 6
        ) -> np.ndarray:
            """Stack neighboring filterbank frames and reduce their frame rate.

            The default seven-frame stack converts 80 features to 560 features.
            Output windows advance by six source frames. Repeating the first
            frame supplies left context; repeating the last frame completes
            the final window without introducing artificial zero-valued context.

            Args:
                inputs: Nonempty ``(T, feature_dim)`` filterbank matrix.
                lfr_m: Positive number of frames concatenated into each output.
                lfr_n: Positive stride between output windows.

            Returns:
                Float32 matrix of shape
                ``(ceil(T / lfr_n), feature_dim * lfr_m)``.

            Raises:
                IndexError: If input contains no frames.
                ValueError: If shapes or stacking parameters are incompatible.
                ZeroDivisionError: If ``lfr_n`` is zero.
            """
            LFR_inputs = []
            T = inputs.shape[0]
            T_lfr = int(np.ceil(T / lfr_n))
            left_padding = np.tile(inputs[0], ((lfr_m - 1) // 2, 1))
            inputs = np.vstack((left_padding, inputs))
            T = T + (lfr_m - 1) // 2
            for i in range(T_lfr):
                if lfr_m <= T - i * lfr_n:
                    LFR_inputs.append(
                        (inputs[i * lfr_n : i * lfr_n + lfr_m]).reshape(1, -1)
                    )
                else:
                    # A short final window is extended with copies of the
                    # final real frame, matching the model's LFR convention.
                    num_padding = lfr_m - (T - i * lfr_n)
                    frame = inputs[i * lfr_n :].reshape(-1)
                    for _ in range(num_padding):
                        frame = np.hstack((frame, inputs[-1]))
                    LFR_inputs.append(frame)
            return np.vstack(LFR_inputs).astype(np.float32)

        def apply_cmvn(self, inputs: np.ndarray) -> np.ndarray:
            """Apply the model's per-feature affine normalization.

            Args:
                inputs: ``(frame_count, feature_dim)`` stacked feature matrix.
                    The feature dimension must match the CMVN statistics.

            Returns:
                Normalized features. NumPy determines the result dtype from the
                input and the float64 normalization statistics.

            Raises:
                ValueError: If input or CMVN dimensions are incompatible.
            """
            frame, dim = inputs.shape
            means = np.tile(self.cmvn[0:1, :dim], (frame, 1))
            vars = np.tile(self.cmvn[1:2, :dim], (frame, 1))
            return (inputs + means) * vars

        def _extract_fbank(self, audio_float: np.ndarray) -> np.ndarray:
            """Extract 80-bin Kaldi log-Mel features from normalized audio.

            Features use 25 ms Hamming windows with a 10 ms frame shift.
            Dithering is disabled for deterministic preprocessing, and incomplete
            edge windows are discarded.

            Args:
                audio_float: Mono float audio at 16 kHz, conventionally in
                    ``[-1, 1]``. Kaldi receives values scaled to PCM magnitude.

            Returns:
                Float32 ``(T, 80)`` filterbank matrix. If no complete window is
                available, returns a ``(1, 80)`` zero sentinel that transcription
                recognizes as insufficient audio.

            Raises:
                ImportError: If kaldi_native_fbank is unavailable.
                Exception: If the native feature extractor rejects the input.
            """
            import kaldi_native_fbank as knf
            opts = knf.FbankOptions()
            opts.frame_opts.samp_freq = 16000
            opts.frame_opts.dither = 0.0
            opts.frame_opts.window_type = "hamming"
            opts.frame_opts.frame_shift_ms = 10.0
            opts.frame_opts.frame_length_ms = 25.0
            opts.mel_opts.num_bins = 80
            opts.energy_floor = 0
            opts.frame_opts.snip_edges = True
            opts.mel_opts.debug_mel = False

            fbank = knf.OnlineFbank(opts)
            # Kaldi expects floating-point samples on the int16 PCM scale,
            # rather than the normalized scale used by neural ASR callers.
            samples = (audio_float * 32768.0).astype(np.float32)
            fbank.accept_waveform(16000, samples.tolist())
            fbank.input_finished()
            frames = [fbank.get_frame(i) for i in range(fbank.num_frames_ready)]
            if not frames:
                return np.zeros((1, 80), dtype=np.float32)
            return np.array(frames, dtype=np.float32)

        def _ctc_greedy_decode(self, logits: np.ndarray) -> str:
            # 6. Greedy CTC-style decoding: collapse adjacent identical
            # IDs and omit blank ID 0. A blank resets the previous token,
            # allowing the same token to appear again after a blank.
            token_ids = np.argmax(logits, axis=0).tolist()
            prev = None
            keep = []
            for tid in token_ids:
                if tid != 0 and tid != prev:
                    keep.append(tid)
                prev = tid
            try:
                text = self.sp.decode_ids(keep)
                import re
                text = re.sub(r'<\|.*?\|>', '', text).strip()

                # Preserve the adapter's English-facing cleanup contract:
                # normalize typographic quotes before retaining ASCII.
                text = (
                    text.replace("’", "'")
                    .replace("‘", "'")
                    .replace("“", '"')
                    .replace("”", '"')
                )
                text = "".join(c for c in text if ord(c) < 128).strip()
            except Exception:
                text = " ".join(str(t) for t in keep)
            return text

        def transcribe(self, audio_float: np.ndarray, language: str = "en") -> str:
            """Run feature extraction, NPU inference, and token decoding.

            Args:
                audio_float: Normalized float32 audio at 16 kHz, mono.
                language: Query language: ``zh``, ``en``, ``yue``, ``ja``, or
                    ``ko``. Unrecognized values use the English query.

            Returns:
                Decoded, tag-free ASCII text. Returns an empty string for
                insufficient features, absent outputs, or inference errors.
                If SentencePiece decoding fails, returns space-separated token
                IDs as the existing diagnostic fallback.

            Notes:
                Errors are printed and contained so a failed chunk does not
                terminate the microphone listening loop. Inputs longer than
                the model's static frame budget are truncated.
            """
            try:
                # 1. Acoustic features: normalized audio -> (T, 80) filterbanks.
                fbank = self._extract_fbank(audio_float)
                if len(fbank) == 0 or (len(fbank) == 1 and np.all(fbank == 0)):
                    return ""

                # 2. Stack seven frames and advance six: (T', 560).
                lfr_feat = self.apply_lfr(fbank, 7, 6)

                # 3. Match the normalization used when training the encoder.
                normalized_feat = self.apply_cmvn(lfr_feat)

                # 4. Prefix language, emotion/event, and text-normalization
                # queries. Advanced indexing retains batch and time axes.
                lang_map = {
                    "zh": 0,
                    "en": 1,
                    "yue": 2,
                    "ja": 3,
                    "ko": 4,
                }
                lang_idx = lang_map.get(language, 1)
                language_query = self.embedding[[[lang_idx]]]  # (1, 1, 560)
                event_emo_query = self.embedding[[[1, 2]]]     # (1, 2, 560)
                text_norm_query = self.embedding[[[15]]]       # (1, 1, 560)
                speech = normalized_feat[np.newaxis, :, :]    # (1, T', 560)

                input_content = np.concatenate([
                    language_query,
                    event_emo_query,
                    text_norm_query,
                    speech,
                ], axis=1).astype(np.float32)

                # Static RKNN input includes the four query frames. Zero-pad
                # short tensors and retain only the prefix of longer tensors.
                RKNN_INPUT_LEN = 171
                T_cat = input_content.shape[1]
                if T_cat < RKNN_INPUT_LEN:
                    input_content = np.pad(
                        input_content,
                        ((0, 0), (0, RKNN_INPUT_LEN - T_cat), (0, 0)),
                    )
                else:
                    input_content = input_content[:, :RKNN_INPUT_LEN, :]

                # 5. The exported model produces vocabulary-by-time logits.
                outputs = self.rknn.inference(inputs=[input_content])
                if outputs is None or len(outputs) == 0:
                    return ""
                logits = outputs[0][0]  # (25055, 171)

                return self._ctc_greedy_decode(logits)
            except Exception as e:
                print(f"[Hearing] RKNN inference error: {e}")
                return ""

        def release(self) -> None:
            """Release the RKNN runtime's native resources.

            Returns:
                None.

            Raises:
                Exception: If RKNNLite resource release fails.
            """
            self.rknn.release()

elif HEARING_OPTION == "vosk":
    from vosk import Model, KaldiRecognizer
    import pyaudio

    language_models = {
        "en": os.path.join(str(RESOURCES_DIR), "vosk-model-small-en-us-0.15"),
        "es": os.path.join(str(RESOURCES_DIR), "vosk-model-small-es-0.42"),
    }


# --- Hearing controller: initialization and model lifecycle -------------------

class Hearing:
    """Coordinate microphone capture, recognition, and robot feedback.

    The whisper backend separates sounddevice callbacks from inference with a
    queue. The other backends use their own blocking capture interfaces.
    ``listen`` collects one session; ``listen_fluid`` additionally supports
    incremental application callbacks and a pure-silence timeout.

    Pronunciation mode preserves the CitrinetGOP routing fix (BUG-261007-03):
    a real requested Citrinet assessor allows standard ASR to populate text,
    while Vosk supplies constrained recognition when Citrinet is unavailable
    or mocked. Runtime fallback and stream handling are retained alongside the
    existing hearing fixes, including BUG-261009-03.

    Attributes:
        texts: Accumulated recognized utterances across listening sessions.
        words: Optional JSON-encoded phrase list for the Vosk backend.
        mic_index: Preferred USB microphone index, or None for the default.
        raw_audio_buffer: Captured VAD-approved 16 kHz float chunks.
        pronunciation_mode: Whether pronunciation-specific routing is enabled.
        pronunciation_grammar: Words used to construct the Vosk grammar.
        pronunciation_engine: Requested pronunciation engine, initially vosk.
        silence_duration: Silence timeout used by listening loops.
        stream_lock: Lock serializing sounddevice stream construction.

    Notes:
        Call ``clear_audio_buffer`` when starting a new recording if previous
        captured audio should not be retained. Listening sessions on the same
        instance must not run concurrently.
    """

    def __init__(self, languages: str | list[str] = "en", verbose: bool = False) -> None:
        """Initialize microphone selection and the configured ASR backend.

        Args:
            languages: Language code or list of codes for the Vosk backend.
                Whisper listening methods currently request English.
            verbose: Enable per-chunk diagnostics and transcription errors.

        Raises:
            ImportError: If a selected backend dependency is unavailable.
            Exception: If device discovery, model loading, or backend audio
                initialization fails. NPU initialization errors are not silently
                converted to CPU initialization.
        """
        print("Initializing hearing ...")
        from gigi.core.config import USE_NPU_TRANSCRIPTION, USE_NPU_PRONUNCIATION
        self.verbose = verbose
        self.recognizer = None
        self.words = None
        self.texts = []
        self.mic_index = self.get_usb_microphone()

        self.raw_audio_buffer = []

        # Pronunciation assets are lazy-loaded to avoid paying their startup
        # cost during ordinary conversation.
        self.pronunciation_mode = False
        self.pronunciation_grammar = []
        self.vosk_model = None
        self.citrinet_gop = None
        self.use_citrinet_gop = USE_NPU_PRONUNCIATION
        self.pronunciation_engine = 'vosk'
        self.silence_duration = SILENCE_DURATION
        self.stream_lock = threading.Lock()

        if HEARING_OPTION == "sr":
            self.recognizer = sr.Recognizer()
        elif HEARING_OPTION == "whisper":
            if USE_NPU_TRANSCRIPTION and _rknn_available:
                self.model = SenseVoiceRKNNTranscriber()
                self.use_rknn = True
                # RKNN handles its feature extraction, but still relies on
                # WebRTC VAD to avoid transcribing noise-only buffers.
                if webrtcvad is not None:
                    self.vad = webrtcvad.Vad(2)
                else:
                    self.vad = None
                self.vad_frame_duration = 30
                self.vad_frame_size = int(
                    TARGET_SAMPLE_RATE * self.vad_frame_duration / 1000
                )
                self.speech_threshold = 0.10
                self.last_vad_speech_time = None
                self.last_segment_words = []
                self.audio_queue = queue.Queue(maxsize=5)
                self._raw_buffer = []
                self._raw_buf_duration = 2.0
            else:
                from faster_whisper import WhisperModel
                from gigi.perception.whisper_helper import WhisperAudioProcessor
                self.use_rknn = False
                self.model = WhisperModel("base", device="cpu", compute_type="int8",
                                          cpu_threads=int(os.environ.get("CT2_INTRA_THREADS", "0") or 0))

                self.audio_processor = WhisperAudioProcessor(
                    native_sample_rate=INPUT_SAMPLE_RATE,
                    target_sample_rate=TARGET_SAMPLE_RATE,
                    energy_threshold=500,
                    buffer_duration=2.0,
                    min_audio_length=0.75,
                    silence_duration=SILENCE_DURATION,
                    debug=verbose,
                )

                # VAD accepts only specific frame durations. Thirty ms at
                # 16 kHz means 480 samples, or 960 bytes of signed 16-bit PCM.
                if webrtcvad is not None:
                    self.vad = webrtcvad.Vad(2)
                else:
                    self.vad = None
                self.vad_frame_duration = 30
                self.vad_frame_size = int(
                    TARGET_SAMPLE_RATE * self.vad_frame_duration / 1000
                )
                self.speech_threshold = 0.10
                self.last_vad_speech_time = None
                self.last_segment_words = []
                self.audio_queue = queue.Queue(maxsize=5)

        elif HEARING_OPTION == "vosk":
            self.languages = []
            if isinstance(languages, str):
                self.languages.append(languages)
            elif isinstance(languages, list):
                self.languages = languages

            self.model = {}
            if language_models:
                for lang in self.languages:
                    if lang in language_models:
                        self.model[lang] = Model(language_models[lang])
            self.words = '["yes", "no", "[unk]"]'
            self.p = pyaudio.PyAudio()
            self.stream = self.p.open(
                input_device_index=self.mic_index,
                format=pyaudio.paInt16,
                channels=1,
                rate=INPUT_SAMPLE_RATE,
                input=True,
                frames_per_buffer=int(INPUT_SAMPLE_RATE / 4),
            )

    def load_vosk_model(self) -> None:
        """Lazily load the English Vosk pronunciation model.

        This pronunciation-specific model uses the existing Resources path
        relative to this module, independently of the main backend model map.

        Returns:
            None. The loaded model is cached in ``self.vosk_model``.

        Raises:
            ImportError: If Vosk is not installed.
            Exception: If Vosk cannot load the model directory.
        """
        if self.vosk_model is None:
            from vosk import Model
            import os
            _resources_dir = str(RESOURCES_DIR)
            vosk_path = os.path.join(_resources_dir, "vosk-model-small-en-us-0.15")
            print(f"[Hearing] Loading Vosk model from {vosk_path}...")
            self.vosk_model = Model(vosk_path)
            print("[Hearing] Vosk model loaded successfully.")

    def load_citrinet_gop(self) -> None:
        """Lazily initialize the pronunciation component's CitrinetGOP hook.

        Loading failure is reported but does not terminate recognition; the
        pronunciation routing logic can then use its Vosk fallback.

        Returns:
            None. A successfully created assessor is cached in
            ``self.citrinet_gop``.
        """
        if self.citrinet_gop is None:
            try:
                from gigi.perception.pronunciation import CitrinetGOP
                self.citrinet_gop = CitrinetGOP()
            except Exception as e:
                print(f"[Hearing] Failed to load CitrinetGOP: {e}")

    # --- Microphone discovery, stream construction, and VAD -------------------

    def get_usb_microphone(self) -> int | None:
        """Find the first sounddevice input whose name contains ``USB``.

        Returns:
            Device index, or None when no matching input exists. None lets
            capture APIs select their default input device.

        Raises:
            AttributeError: If sounddevice is unavailable.
            Exception: If PortAudio device enumeration fails.
        """
        devices = sd.query_devices()
        usb_devices = [
            i for i, device in enumerate(devices)
            if device['max_input_channels'] > 0 and "USB" in device["name"]
        ]
        if len(usb_devices) > 0:
            return usb_devices[0]
        return None

    def _open_input_stream(self, callback: Callable[..., None]) -> Any | None:
        """Construct a sounddevice stream, retrying with the default device.

        A short delay precedes construction, and the instance lock serializes
        construction attempts. The returned stream is not entered here; callers
        use its context manager to start capture and close it afterward.

        Args:
            callback: sounddevice callback accepting input samples, frame count,
                timing information, and status flags.

        Returns:
            Mono int16 InputStream at INPUT_SAMPLE_RATE, or None if both the
            selected-device attempt and any applicable fallback fail.

        Notes:
            Stream construction errors are printed and contained. This lock
            does not make simultaneous listening sessions safe.
        """
        import time
        time.sleep(0.15)
        # Guider-We: a connected AirPods/headset in call ("talk") mode is the
        # microphone; otherwise the robot's own microphone below is used.
        try:
            from gigi.hardware import headset as _headset

            headset_stream = _headset.open_input_stream(INPUT_SAMPLE_RATE, callback, 8192)
            if headset_stream is not None:
                # AirPods: a more sensitive voice detector, so soft speech counts.
                try:
                    if webrtcvad is not None and getattr(self, "vad", None) is not None:
                        self.vad = webrtcvad.Vad(1)
                    if hasattr(self, "speech_threshold"):
                        self.speech_threshold = min(self.speech_threshold, 0.06)
                except Exception:
                    pass
                return headset_stream
            if _headset.airpods_only():
                # Guider-We: the robot's own microphone is never used.
                _headset.note_robot_mic_off()
                time.sleep(1.0)               # no busy loop while waiting for the AirPods
                return None
        except Exception as e:
            print(f"[Hearing] Headset microphone check failed: {e}")
            if os.environ.get("GUIDER_MIC", "airpods").strip().lower() != "any":
                time.sleep(1.0)
                return None
        with self.stream_lock:
            stream = None
            try:
                print(
                    f"[Hearing] Attempting to open sd.InputStream "
                    f"with mic_index={self.mic_index}..."
                )
                stream = sd.InputStream(
                    samplerate=INPUT_SAMPLE_RATE,
                    channels=1,
                    device=self.mic_index,
                    callback=callback,
                    blocksize=8192,
                    dtype='int16',
                )
                print(
                    f"[Hearing] Successfully opened InputStream "
                    f"on device {self.mic_index}."
                )
            except Exception as e:
                print(
                    f"[Hearing] Failed to open InputStream "
                    f"with mic_index={self.mic_index}: {e}"
                )
                if self.mic_index is not None:
                    print("[Hearing] Retrying with default device index (None)...")
                    try:
                        stream = sd.InputStream(
                            samplerate=INPUT_SAMPLE_RATE,
                            channels=1,
                            device=None,
                            callback=callback,
                            blocksize=8192,
                            dtype='int16',
                        )
                        print("[Hearing] Successfully opened InputStream on default device.")
                    except Exception as e2:
                        print(f"[Hearing] Failed to open InputStream on default device: {e2}")
                        import traceback
                        traceback.print_exc()
                else:
                    import traceback
                    traceback.print_exc()
            return stream

    # --- Guider-We: whole-sentence recognition ---------------------------------
    # Short commands ("door", "take me to the door") were cut into 2-second
    # slices that were recognised one by one, so a word on a slice boundary
    # was split in half and misheard. In utterance mode the speech is
    # collected (with a little audio before it) and recognised in ONE pass
    # once the person stops talking.
    UTTERANCE_MAX_SECONDS = 9.5          # SenseVoice NPU model takes ~10 s at most

    def _reset_utterance(self) -> None:
        self._utt_lock = getattr(self, "_utt_lock", None) or threading.Lock()
        with self._utt_lock:
            self._utt_chunks: list[np.ndarray] = []
            self._utt_prev: np.ndarray | None = None
            self._utt_samples = 0
        self.last_vad_speech_time = None

    def _add_utterance_chunk(self, chunk: np.ndarray, speech: bool) -> None:
        """Callback side: keep speech chunks (+ one chunk before, + the pauses inside)."""
        if not hasattr(self, "_utt_lock"):
            self._reset_utterance()
        with self._utt_lock:
            if speech:
                if not self._utt_chunks and self._utt_prev is not None:
                    self._utt_chunks.append(self._utt_prev)       # the start of the first word
                    self._utt_samples += len(self._utt_prev)
                self.last_vad_speech_time = time.time()
            if speech or self._utt_chunks:
                self._utt_chunks.append(chunk)
                self._utt_samples += len(chunk)
            else:
                self._utt_prev = chunk

    def _take_utterance(self) -> np.ndarray | None:
        with self._utt_lock:
            chunks = self._utt_chunks
            self._utt_chunks, self._utt_prev, self._utt_samples = [], None, 0
        if not chunks:
            return None
        audio = np.concatenate(chunks).astype(np.float32)
        return audio[: int(TARGET_SAMPLE_RATE * self.UTTERANCE_MAX_SECONDS)]

    def _listen_utterance(self, stop_event: threading.Event | None) -> str:
        """Wait for speech, then for ``silence_duration`` of quiet; recognise once."""
        self._reset_utterance()
        previous = getattr(self, "_raw_buf_duration", None)
        proc = getattr(self, "audio_processor", None)
        proc_prev = (proc.buffer_duration, proc.min_audio_length) if proc is not None else None
        if getattr(self, "use_rknn", False):
            self._raw_buf_duration = 0.5     # finer start/end detection (recognition is done once)
        elif proc is not None:
            # CPU (faster-whisper): 0.5 s pieces instead of 2 s, so the end of
            # the sentence is noticed ~1.5 s sooner.
            proc.buffer_duration, proc.min_audio_length = 0.5, 0.25
        try:
            return self._wait_and_recognise(stop_event)
        finally:
            if previous is not None:
                self._raw_buf_duration = previous
            if proc_prev is not None:
                proc.buffer_duration, proc.min_audio_length = proc_prev

    def _wait_and_recognise(self, stop_event: threading.Event | None) -> str:
        max_samples = int(TARGET_SAMPLE_RATE * self.UTTERANCE_MAX_SECONDS)
        while True:
            time.sleep(0.05)
            stopping = stop_event is not None and stop_event.is_set()
            with self._utt_lock:
                have = self._utt_samples
            if have == 0:
                if stopping:
                    return ""
                continue
            quiet_for = time.time() - (self.last_vad_speech_time or time.time())
            if stopping or quiet_for > self.silence_duration or have >= max_samples:
                break
        audio = self._take_utterance()
        if audio is None or len(audio) < TARGET_SAMPLE_RATE * 0.3:
            return ""
        if len(audio) < 8000:                # recogniser needs >= 0.5 s: pad with silence
            audio = np.pad(audio, (0, 8000 - len(audio)))
        self.last_segment_words = []
        t0 = time.time()
        self._fast_decode = True             # one short sentence: greedy, no timestamps, no 2nd VAD
        try:
            text = self.transcribe_with_dedup(audio, language="en")
        finally:
            self._fast_decode = False
        self.last_recognition_seconds = round(time.time() - t0, 2)
        print(f"Transcription ({self.last_recognition_seconds}s): {text}")
        return (text or "").strip()

    def contains_speech(self, audio_data: np.ndarray) -> bool:
        """Classify a PCM chunk using the fraction of speech-positive frames.

        Args:
            audio_data: Mono audio at TARGET_SAMPLE_RATE, on the int16 PCM
                amplitude scale.

        Returns:
            True if the valid-frame speech fraction meets
            ``self.speech_threshold``. Empty chunks and chunks without any
            successfully classified complete frames return False.

        Notes:
            Incomplete trailing frames are discarded. VAD exceptions skip the
            affected frame, so only successful classifications enter the
            denominator and division by zero is avoided.
        """
        if self.vad is None:
            # Use PCM amplitude when the optional VAD is unavailable. Widen
            # before abs to avoid overflowing the most negative int16 sample.
            amplitudes = np.abs(audio_data.astype(np.float64))
            return bool(np.any(np.isfinite(amplitudes) & (amplitudes > 500)))

        audio_bytes = audio_data.astype(np.int16).tobytes()
        speech_frames = 0
        total_frames = 0

        for i in range(0, len(audio_bytes), self.vad_frame_size * 2):
            frame = audio_bytes[i:i + self.vad_frame_size * 2]
            if len(frame) < self.vad_frame_size * 2:
                continue
            try:
                if self.vad.is_speech(frame, TARGET_SAMPLE_RATE):
                    speech_frames += 1
                total_frames += 1
            except Exception:
                continue

        if total_frames == 0:
            return False
        return (speech_frames / total_frames) >= self.speech_threshold

    # --- Recognition cleanup and pronunciation routing -----------------------

    def remove_duplicate_words(self, current_words: list[str]) -> list[str]:
        """Remove unknown tags and overlap with the preceding ASR chunk.

        Args:
            current_words: Ordered word tokens from the current transcription.

        Returns:
            Tokens after removing the longest exact suffix/prefix overlap.
            Empty input or an input containing only filtered tags returns [].

        Notes:
            Overlap matching is case-sensitive. At most ten current tokens are
            retained as history, including when all current tokens overlap.
        """
        if not current_words:
            return []
        import re
        current_words = [
            w for w in current_words
            if w
            and w.lower() not in ("[unk]", "unk", "<unk>")
            and not re.match(r'^<.*?>$', w)
        ]
        if not current_words:
            return []

        if self.last_segment_words:
            overlap_length = 0
            # Search every candidate length so the largest matching suffix of
            # the previous chunk is removed from the new chunk's prefix.
            for i in range(1, min(len(self.last_segment_words), len(current_words)) + 1):
                if self.last_segment_words[-i:] == current_words[:i]:
                    overlap_length = i
            unique_words = current_words[overlap_length:]
        else:
            unique_words = current_words

        self.last_segment_words = (
            current_words[-10:] if len(current_words) > 10 else current_words
        )
        return unique_words

    def _is_hallucination(self, text: str) -> bool:
        """Detect a repeated four-word phrase characteristic of ASR looping.

        Args:
            text: Recognition result to inspect.

        Returns:
            True if a four-word window occurs as a substring more than twice.
            Results shorter than six words are not rejected by this heuristic.

        Notes:
            This is a lightweight, case-sensitive repetition heuristic, not a
            semantic determination of whether speech was actually present.
        """
        words = text.strip().split()
        if len(words) < 6:
            return False
        for i in range(len(words) - 3):
            chunk = " ".join(words[i:i + 4])
            if text.count(chunk) > 2:
                return True
        return False

    def transcribe_with_dedup(
        self, audio_float: np.ndarray, language: str = "en"
    ) -> str:
        """Recognize a chunk using pronunciation routing or the main ASR model.

        Args:
            audio_float: Normalized mono float audio at 16 kHz.
            language: Language requested from SenseVoice or faster-whisper.

        Returns:
            Recognized text, or an empty string for clips shorter than 8000
            samples, rejected repetition, no recognition, or contained backend
            errors. Main ASR paths apply overlap removal. The constrained Vosk
            pronunciation path returns its text directly.

        Notes:
            When Citrinet is explicitly selected, enabled, and not mocked,
            standard ASR remains responsible for recognized text. This avoids
            substituting Vosk chunk decoding for the real NPU pronunciation
            pipeline (BUG-261007-03). A new Vosk recognizer is created per
            fallback chunk with the configured grammar plus ``[unk]``.
        """
        if len(audio_float) < (4800 if getattr(self, 'pronunciation_mode', False) else 8000):
            return ""

        if getattr(self, 'pronunciation_mode', False):
            is_citrinet_engine = (
                getattr(self, 'pronunciation_engine', 'vosk') == 'citrinet'
            )
            if is_citrinet_engine and getattr(self, 'use_citrinet_gop', True):
                self.load_citrinet_gop()

            if (
                is_citrinet_engine
                and getattr(self, 'citrinet_gop', None) is not None
                and not self.citrinet_gop.use_mock
            ):
                # The real assessor consumes captured audio through the
                # pronunciation component. Continue into regular ASR so the
                # listening loop still receives text and populates self.texts.
                pass
            else:
                try:
                    self.load_vosk_model()
                    from vosk import KaldiRecognizer
                    import re

                    grammar_list = [
                        w.lower().replace("’", "'")
                        for w in getattr(self, 'pronunciation_grammar', [])
                        if w
                    ]
                    grammar_list = [re.sub(r"[^\w']", "", w) for w in grammar_list]
                    grammar_list = [w for w in grammar_list if w]

                    # An unknown-word alternative prevents forcing every
                    # sound into one of the supplied pronunciation words.
                    if "[unk]" not in grammar_list:
                        grammar_list.append("[unk]")

                    grammar_json = json.dumps(grammar_list)
                    rec = KaldiRecognizer(self.vosk_model, 16000, grammar_json)

                    audio_int16 = np.clip(
                        np.nan_to_num(audio_float * 32767.0, nan=0.0),
                        -32768, 32767,
                    ).astype(np.int16)
                    rec.AcceptWaveform(audio_int16.tobytes())
                    result_json = json.loads(rec.FinalResult())
                    text = result_json.get("text", "")
                    text = " ".join([
                        w for w in text.split() if w.lower() not in ("[unk]", "unk")
                    ])

                    if self.verbose:
                        print(
                            f"[Vosk Pronunciation] Grammar: {grammar_json} "
                            f"-> Result: '{text}'"
                        )
                    return text
                except Exception as e:
                    # Preserve standard-ASR fallback if pronunciation loading,
                    # grammar construction, or Vosk decoding fails.
                    print(f"[Vosk Pronunciation] Error: {e}")

        if getattr(self, 'use_rknn', False):
            try:
                result = self.model.transcribe(audio_float, language=language)
                if not result:
                    return ""
                current_words = result.strip().split()
                unique_words = self.remove_duplicate_words(current_words)
                if not unique_words:
                    return ""
                result = " ".join(unique_words)
                if self._is_hallucination(result):
                    if self.verbose:
                        print("[RKNN] Hallucination detected, discarding.")
                    return ""
                return result
            except Exception as e:
                if self.verbose:
                    print(f"[RKNN] Transcription error: {e}")
                return ""
        else:
            try:
                fast = getattr(self, "_fast_decode", False)
                segments, info = self.model.transcribe(
                    audio_float,
                    beam_size=1 if fast else BEAM_SIZE,
                    best_of=1 if fast else BEST_OF,
                    language=language,
                    condition_on_previous_text=False,
                    word_timestamps=not fast,
                    without_timestamps=fast,
                    vad_filter=VAD_FILTER and not fast,
                    no_speech_threshold=NO_SPEECH_THRESHOLD,
                    repetition_penalty=REPETITION_PENALTY,
                    compression_ratio_threshold=2.4,
                    temperature=0.0,
                )

                # Iterating segments performs faster-whisper's lazy decoding.
                # Keep it inside the exception boundary, not just the initial
                # transcribe call.
                current_words = []
                for segment in segments:
                    words = segment.text.strip().split()
                    current_words.extend(words)

                if not current_words:
                    return ""

                unique_words = self.remove_duplicate_words(current_words)
                if not unique_words:
                    return ""

                result = " ".join(unique_words)
                if self._is_hallucination(result):
                    if self.verbose:
                        print("[VAD] Hallucination detected, discarding.")
                    return ""
                return result

            except Exception as e:
                if self.verbose:
                    print(f"Transcription error: {e}")
                return ""

    # --- Vosk timeline and phrase helpers ------------------------------------

    def merge_confidence_generic(
        self, all_words: list[dict[str, Any]], min_interval: float = 0.01
    ) -> list[dict[str, Any]]:
        """Merge overlapping multilingual word timelines by confidence.

        Args:
            all_words: Word dictionaries containing ``start``, ``end``,
                ``conf``, ``word``, and ``lang``. Times are in seconds.
            min_interval: Minimum duration of a boundary interval to consider.

        Returns:
            Ordered dictionaries containing only ``word`` and ``lang``.
            Consecutive selected words with identical text are collapsed.
            Empty input returns an empty list.

        Raises:
            KeyError: If an input dictionary lacks a required field.
            TypeError: If timing or confidence fields cannot be compared.

        Notes:
            Every unique start/end time partitions the timeline. For each
            interval, only words covering the entire interval are eligible.
            Ties use the first eligible word, following Python's ``max``.
        """
        boundaries = sorted({t for w in all_words for t in (w['start'], w['end'])})
        merged, last_word = [], None

        for t0, t1 in zip(boundaries, boundaries[1:]):
            if (t1 - t0) < min_interval:
                continue
            covering = [
                w for w in all_words if w['start'] <= t0 and w['end'] >= t1
            ]
            if not covering:
                continue
            best = max(covering, key=lambda w: w['conf'])
            if best['word'] != last_word:
                merged.append({'word': best['word'], 'lang': best['lang']})
                last_word = best['word']

        return merged

    def detect_words(
        self,
        unique_words: dict[str, set[str]] | None = None,
        words_heard: list[dict[str, Any]] | None = None,
    ) -> list[str] | None:
        """Map recognized words to phrases using phrase-distinguishing tokens.

        Args:
            unique_words: Mapping from phrases to their distinguishing token
                sets. Supply a mapping when words are being inspected.
            words_heard: Iterable list of dictionaries containing ``word``.
                Callers must supply a list, even when it is empty.

        Returns:
            Matched phrases, or None if none match. Each recognized word
            contributes at most one phrase; repeated matches are retained.

        Raises:
            TypeError: If ``words_heard`` is None or otherwise noniterable.
            AttributeError: If ``unique_words`` is not a mapping when inspected.
            KeyError: If a recognized-word dictionary lacks ``word``.

        Notes:
            Defaults are None to avoid shared mutable defaults. This helper
            performs token membership, not ordered full-phrase matching.
        """
        words_detected = []
        for w in words_heard:
            for phrase, phrase_words in unique_words.items():
                if w['word'] in phrase_words:
                    words_detected.append(phrase)
                    break
        return words_detected if words_detected else None

    # --- Blocking listening sessions -----------------------------------------

    def listen(self, stop_event: threading.Event | None = None) -> None:
        """Capture and recognize a session using the selected backend.

        Args:
            stop_event: Optional cooperative cancellation event. Whisper and
                Vosk poll it between chunks; speech_recognition uses its own
                blocking timeout. Normal successful completion sets the event.

        Returns:
            None. Recognized results are appended to ``self.texts``; whisper
            speech chunks are also appended to ``self.raw_audio_buffer``.

        Raises:
            json.JSONDecodeError: If a configured phrase list is invalid JSON.
            Exception: If uncaught capture or backend operations fail. Thread
                wrappers provide an outer error boundary.

        Notes:
            Whisper stops after recognized text followed by sufficient
            VAD-measured silence, or cancellation. Unlike ``listen_fluid``, it
            has no pure-silence timeout. Vosk stops on a distinguishing phrase
            token or cancellation. An optional attached ``face`` receives
            listening feedback during the session.
        """
        if getattr(self, 'face', None):
            self.face.feedback_state = "listening"
        unique_words = {}
        if self.words:
            all_phrase_words = {
                phrase: set(phrase.split()) for phrase in json.loads(self.words)
            }
            unique_words = {
                phrase: set(phrase.split()) for phrase in json.loads(self.words)
            }
            # Remove tokens shared with another phrase: a remaining token can
            # distinguish this phrase in the Vosk partial-result stream.
            for phrase, phrase_words in all_phrase_words.items():
                for phrase2, phrase2_words in all_phrase_words.items():
                    if phrase != phrase2:
                        unique_words[phrase] -= phrase2_words

        if HEARING_OPTION == "sr":
            with sr.Microphone(device_index=self.mic_index) as source:
                print("Adjusting for ambient noise... Please wait.")
                self.recognizer.adjust_for_ambient_noise(source, duration=1)
                print("Listening for speech...")
                try:
                    audio = self.recognizer.listen(source, timeout=10)
                    print("Processing speech...")
                    text = self.recognizer.recognize_sphinx(audio)
                    self.texts.append(text)
                    print(f"Recognized speech: {text}")
                    if stop_event is not None:
                        stop_event.set()
                except sr.WaitTimeoutError:
                    print("No speech detected within the timeout period.")
                except sr.UnknownValueError:
                    print("Speech was unclear or not recognized.")
                except sr.RequestError as e:
                    print(f"Error with the speech recognition engine: {e}")

        elif HEARING_OPTION == "whisper":
            # Session queues are intentionally recreated with the existing
            # unbounded behavior; constructor queues have a bounded capacity.
            self.audio_queue = queue.Queue()
            self.last_vad_speech_time = None
            text = ""
            self.last_segment_words = []

            stream = self._open_input_stream(self.audio_callback_optimized)
            if stream is None:
                print("[Hearing] Failed to initialize microphone. Exiting listen.")
                return

            if getattr(self, "utterance_mode", False):
                with stream:
                    print("Listening (whole sentence)... Speak into the microphone.")
                    text = self._listen_utterance(stop_event)
                if text:
                    self.texts.append(text)
                if stop_event is not None:
                    stop_event.set()
                return

            with stream:
                print("Listening... Speak into the microphone.")

                while True:
                    if stop_event and stop_event.is_set():
                        break
                    try:
                        audio_float = self.audio_queue.get(timeout=0.3)
                    except queue.Empty:
                        # The timestamp belongs to VAD-positive capture, not
                        # inference completion, so model latency does not
                        # itself refresh the silence timer.
                        if (
                            self.last_vad_speech_time is not None
                            and len(text.split()) >= 1
                            and time.time() - self.last_vad_speech_time
                            > self.silence_duration
                        ):
                            print("Silence detected. Stopping transcription.")
                            break
                        continue

                    self.raw_audio_buffer.append(audio_float)
                    transcription = self.transcribe_with_dedup(
                        audio_float, language="en"
                    )

                    if transcription:
                        print(f"Transcription: {transcription}")
                        text += transcription + " "

                    if self.verbose:
                        vad_age = (
                            time.time() - self.last_vad_speech_time
                            if self.last_vad_speech_time else 0
                        )
                        print(f"words: {len(text.split())}, silence: {vad_age:.1f}s")

                if text.strip():
                    self.texts.append(text.strip())

                if stop_event is not None:
                    stop_event.set()

        elif HEARING_OPTION == "vosk":
            recognizers = {}
            for lang, model in self.model.items():
                if self.words:
                    rec = KaldiRecognizer(model, INPUT_SAMPLE_RATE, self.words)
                else:
                    rec = KaldiRecognizer(model, INPUT_SAMPLE_RATE)
                rec.SetWords(True)
                recognizers[lang] = rec
            print("Start listening ...")

            self.stream.start_stream()
            # Discard already available samples before this session's decoding.
            self.stream.read(
                self.stream.get_read_available(), exception_on_overflow=False
            )

            words_detected = []
            while True:
                if stop_event and stop_event.is_set():
                    break
                data = self.stream.read(
                    int(INPUT_SAMPLE_RATE / 4), exception_on_overflow=False
                )
                words_heard = []
                for lang, r in recognizers.items():
                    r.AcceptWaveform(data)
                    partial_result = r.PartialResult()
                    try:
                        partial_json = json.loads(partial_result)['partial']
                        if len(partial_json) > 0:
                            for apw in partial_json.split(' '):
                                words_heard.append({"lang": lang, "word": apw})
                    except Exception as e:
                        print(f"Error parsing partial result for {lang}: {e}")
                words_detected = self.detect_words(
                    unique_words=unique_words, words_heard=words_heard
                ) or []
                if words_detected:
                    break

            self.stream.stop_stream()

            all_words = []
            for lang, rec in recognizers.items():
                res = json.loads(rec.FinalResult())
                for w in res.get("result", []):
                    w["lang"] = lang
                    all_words.append(w)
            for lang, rec in recognizers.items():
                rec.Reset()

            if len(all_words) == 0:
                for wd in words_detected:
                    self.texts.append(wd)

            merged = self.merge_confidence_generic(all_words)
            words = " ".join(f"{w['word']}" for w in merged)

            if self.words:
                all_phrase_words = {
                    phrase: set(phrase.split()) for phrase in json.loads(self.words)
                }
                unique_words = {
                    phrase: set(phrase.split()) for phrase in json.loads(self.words)
                }
                for phrase, phrase_words in all_phrase_words.items():
                    for phrase2, phrase2_words in all_phrase_words.items():
                        if phrase != phrase2:
                            unique_words[phrase] -= phrase2_words
                for w in merged:
                    for phrase, phrase_words in unique_words.items():
                        if w['word'] in phrase_words:
                            if phrase not in self.texts:
                                self.texts.append(phrase)
                            break
            else:
                self.texts.append(words)

            if stop_event is not None:
                stop_event.set()
        if getattr(self, 'face', None):
            self.face.feedback_state = None

    # --- Audio callback and captured-audio utilities --------------------------

    def audio_callback_optimized(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: Any,
    ) -> None:
        """Buffer captured PCM and enqueue only VAD-approved speech chunks.

        Args:
            indata: sounddevice input array, configured as mono int16 PCM.
            frames: Number of captured frames, supplied by sounddevice.
            time_info: PortAudio timing metadata, supplied by sounddevice.
            status: PortAudio callback status flags, supplied by sounddevice.

        Returns:
            None. Updates buffering state, the VAD speech timestamp, and the
            transcription queue.

        Notes:
            RKNN uses a simple native-rate accumulation buffer followed by
            resampling; faster-whisper delegates buffering and resampling to
            WhisperAudioProcessor. No model inference occurs in this callback.
            If a bounded queue fills, the oldest chunk is discarded so fresher
            speech can be queued. Empty capture blocks are ignored.
        """
        # Copy because PortAudio may reuse its input memory after the callback.
        audio_data = indata.flatten().copy()
        if len(audio_data) == 0:
            return

        if getattr(self, 'use_rknn', False):
            audio_float = audio_data.astype(np.float32) / 32768.0
            self._raw_buffer.append(audio_float)

            total_samples = sum(len(c) for c in self._raw_buffer)
            if total_samples >= int(INPUT_SAMPLE_RATE * self._raw_buf_duration):
                audio_chunk_native = np.concatenate(self._raw_buffer)
                self._raw_buffer = []

                # Resample in PCM units for VAD, then return to normalized
                # float32 units for SenseVoice feature extraction.
                audio_int16_native = np.clip(
                    np.nan_to_num(audio_chunk_native * 32768.0, nan=0.0),
                    -32768, 32767,
                ).astype(np.int16)
                audio_int16_resampled = resample_audio(
                    audio_int16_native, INPUT_SAMPLE_RATE, TARGET_SAMPLE_RATE
                )
                audio_chunk_resampled = (
                    audio_int16_resampled.astype(np.float32) / 32768.0
                )

                speech = self.contains_speech(audio_int16_resampled)
                if getattr(self, "utterance_mode", False):
                    self._add_utterance_chunk(audio_chunk_resampled, speech)
                    return
                if speech:
                    self.last_vad_speech_time = time.time()
                    try:
                        self.audio_queue.put_nowait(audio_chunk_resampled)
                    except queue.Full:
                        try:
                            self.audio_queue.get_nowait()
                            self.audio_queue.put_nowait(audio_chunk_resampled)
                        except (queue.Empty, queue.Full):
                            # The consumer may race with queue eviction.
                            pass
        else:
            if hasattr(self, 'audio_processor'):
                self.audio_processor.add_to_buffer(audio_data)

                if self.audio_processor.should_process_buffer():
                    audio_float = self.audio_processor.get_buffered_audio()

                    if audio_float is not None and len(audio_float) > 0:
                        audio_int16 = np.clip(
                            np.nan_to_num(audio_float * 32768.0, nan=0.0),
                            -32768, 32767,
                        ).astype(np.int16)

                        speech = self.contains_speech(audio_int16)
                        if getattr(self, "utterance_mode", False):
                            self._add_utterance_chunk(audio_float, speech)
                            return
                        if speech:
                            self.last_vad_speech_time = time.time()
                            try:
                                self.audio_queue.put_nowait(audio_float)
                            except queue.Full:
                                try:
                                    self.audio_queue.get_nowait()
                                    self.audio_queue.put_nowait(audio_float)
                                except (queue.Empty, queue.Full):
                                    pass

    def is_silent(self, audio: np.ndarray) -> bool | np.bool_:
        """Compare mean absolute sample amplitude with SILENCE_THRESHOLD.

        Args:
            audio: Audio samples, normally normalized floating-point values.

        Returns:
            Boolean comparison result. Empty input or a NaN mean compares
            False under NumPy's existing behavior.

        Notes:
            This amplitude helper is separate from the WebRTC VAD gate.
            Input dtype and amplitude scale affect the result; no normalization
            or integer widening is performed here.
        """
        return np.abs(audio).mean() < SILENCE_THRESHOLD

    def check_audio_levels(self, audio_chunk: np.ndarray) -> float | np.floating:
        """Compute mean absolute amplitude for microphone diagnostics.

        Args:
            audio_chunk: Numeric sample array in the caller's amplitude scale.

        Returns:
            NumPy mean absolute amplitude. Empty input or NaN-containing input
            yields NaN under the existing NumPy reduction behavior. This method
            returns the value; it does not print it.

        Notes:
            No dtype conversion is performed before taking the absolute value.
        """
        return np.abs(audio_chunk).mean()

    def get_full_audio(self) -> np.ndarray | None:
        """Concatenate captured speech chunks for downstream audio processing.

        Returns:
            One-dimensional 16 kHz floating-point audio from whisper-backend
            capture, or None if no chunks were collected. Concatenation creates
            a new array and leaves the stored chunks intact.

        Raises:
            ValueError: If externally supplied buffer entries have incompatible
                shapes.

        Example:
            >>> audio = hearing.get_full_audio()
            >>> if audio is not None:
            ...     duration_seconds = len(audio) / TARGET_SAMPLE_RATE
        """
        if self.raw_audio_buffer:
            return np.concatenate(self.raw_audio_buffer)
        return None

    def clear_audio_buffer(self) -> None:
        """Discard audio retained for speaker recognition or pronunciation.

        Returns:
            None.

        Notes:
            Does not clear recognized text, the callback accumulation buffer,
            or the transcription queue.
        """
        self.raw_audio_buffer = []
        self._raw_buffer = []

    # --- Threaded listening API ----------------------------------------------

    def hearing_thread(
        self, stop_event: threading.Event | None = None
    ) -> threading.Thread:
        """Create an unstarted thread running an exception-contained listen loop.

        Args:
            stop_event: Cooperative cancellation event. If omitted, a fresh
                event is created for this thread.

        Returns:
            A non-daemon Thread. The caller is responsible for starting and,
            when appropriate, joining it.

        Notes:
            Unhandled listen errors print a traceback and reset available face
            feedback. They are not propagated to the thread's creator.

        Example:
            >>> stop = threading.Event()
            >>> worker = hearing.hearing_thread(stop)
            >>> worker.start()
            >>> stop.set()
            >>> worker.join()
        """
        if stop_event is None:
            stop_event = threading.Event()

        def safe_listen(*args: Any, **kwargs: Any) -> None:
            """Invoke listen and contain failures at the thread boundary.

            Args:
                *args: Positional arguments forwarded to ``listen``.
                **kwargs: Keyword arguments forwarded to ``listen``.

            Returns:
                None. Failures are logged and optional face feedback is reset.
            """
            try:
                self.listen(*args, **kwargs)
            except Exception as e:
                print(f"[Hearing] Critical exception in listen thread: {e}")
                import traceback
                traceback.print_exc()
                if getattr(self, 'face', None):
                    self.face.feedback_state = None
                    if hasattr(self.face, 'set_reading_status'):
                        self.face.set_reading_status("idle")

        return threading.Thread(target=safe_listen, args=[stop_event])

    # --- Incremental / fluid listening ---------------------------------------

    def listen_fluid(
        self,
        stop_event: threading.Event | None = None,
        check_callback: Callable[[str], bool] | None = None,
        n_transcripts: int = 1,
        silence_duration: float = 5.0,
    ) -> None:
        """Listen with periodic accumulated-text checks and silence termination.

        Args:
            stop_event: Optional cooperative cancellation event. Normal
                completion sets it.
            check_callback: Called with accumulated, stripped session text after
                each group of successful transcriptions. A truthy return stops
                listening early.
            n_transcripts: Successful chunks required between callback checks.
                Empty recognition results do not increment the count.
            silence_duration: Seconds of pure silence, or silence after
                VAD-positive capture, before the whisper session ends.

        Returns:
            None. Appends nonempty accumulated text to ``self.texts`` and
            captures speech chunks in ``self.raw_audio_buffer``.

        Raises:
            Exception: If capture, callback execution, or other operations fail
                outside their local error boundaries.

        Notes:
            speech_recognition and Vosk delegate to ``listen`` and do not gain
            the incremental callback behavior. Pronunciation mode sets the RKNN
            accumulation target to 0.4 seconds for low-latency capture; the
            transcription method retains its independent 8000-sample minimum.
            Silence and buffer-duration settings are retained on the instance
            after the call.
        """
        previous_silence_duration = self.silence_duration
        had_raw_buf_duration = hasattr(self, '_raw_buf_duration')
        previous_raw_buf_duration = getattr(self, '_raw_buf_duration', None)
        try:
            self.silence_duration = silence_duration
            if getattr(self, 'pronunciation_mode', False):
                self._raw_buf_duration = 0.4

            if getattr(self, 'face', None):
                self.face.feedback_state = "listening"
                if hasattr(self.face, 'set_reading_status'):
                    self.face.set_reading_status("listening")
            if HEARING_OPTION == "sr" or HEARING_OPTION == "vosk":
                self.listen(stop_event)
                if getattr(self, 'face', None):
                    self.face.feedback_state = None
                    if hasattr(self.face, 'set_reading_status'):
                        self.face.set_reading_status("idle")
                return

            if HEARING_OPTION == "whisper":
                self.audio_queue = queue.Queue()
                self.last_vad_speech_time = None
                start_listen_time = time.time()
                text = ""
                chunk_count = 0
                self.last_segment_words = []

                stream = self._open_input_stream(self.audio_callback_optimized)
                if stream is None:
                    print("[Hearing] Failed to initialize microphone. Exiting listen_fluid.")
                    return

                with stream:
                    print(
                        f"Fluid Listening (silence_duration={self.silence_duration}s)... "
                        "Speak into the microphone."
                    )

                    while True:
                        if stop_event and stop_event.is_set():
                            break

                        try:
                            if (
                                getattr(self, 'face', None)
                                and hasattr(self.face, 'set_reading_status')
                            ):
                                self.face.set_reading_status("listening")
                            audio_float = self.audio_queue.get(timeout=0.5)
                        except queue.Empty:
                            # Before any detected speech, use the session start as
                            # the timer origin. After speech, use the last VAD hit,
                            # regardless of whether ASR produced useful text.
                            if self.last_vad_speech_time is not None:
                                if (
                                    time.time() - self.last_vad_speech_time
                                    > self.silence_duration
                                ):
                                    print(
                                        "Silence detected after speech "
                                        f"({self.silence_duration}s). "
                                        "Stopping transcription."
                                    )
                                    break
                            else:
                                if time.time() - start_listen_time > self.silence_duration:
                                    print(
                                        f"Pure silence detected ({self.silence_duration}s). "
                                        "Stopping transcription."
                                    )
                                    break
                            continue

                        if (
                            getattr(self, 'face', None)
                            and hasattr(self.face, 'set_reading_status')
                        ):
                            self.face.set_reading_status("transcribing")
                        self.raw_audio_buffer.append(audio_float)
                        transcription = self.transcribe_with_dedup(
                            audio_float, language="en"
                        )

                        if transcription:
                            print(f"Transcription: {transcription}")
                            text += transcription + " "
                            chunk_count += 1

                            if check_callback and chunk_count >= n_transcripts:
                                is_done = check_callback(text.strip())
                                if is_done:
                                    print("Fluid listening callback detected 'done'. Stopping.")
                                    if stop_event is not None:
                                        stop_event.set()
                                    break
                                else:
                                    chunk_count = 0

                        if self.verbose:
                            vad_age = (
                                time.time() - self.last_vad_speech_time
                                if self.last_vad_speech_time
                                else (time.time() - start_listen_time)
                            )
                            print(f"words: {len(text.split())}, silence: {vad_age:.1f}s")

                    if text.strip():
                        self.texts.append(text.strip())

                    if stop_event is not None:
                        stop_event.set()
            if getattr(self, 'face', None):
                self.face.feedback_state = None
                if hasattr(self.face, 'set_reading_status'):
                    self.face.set_reading_status("idle")
        finally:
            self.silence_duration = previous_silence_duration
            if had_raw_buf_duration:
                self._raw_buf_duration = previous_raw_buf_duration
            elif hasattr(self, '_raw_buf_duration'):
                del self._raw_buf_duration

    def hearing_fluid_thread(
        self,
        stop_event: threading.Event | None = None,
        check_callback: Callable[[str], bool] | None = None,
        n_transcripts: int = 1,
        silence_duration: float = 5.0,
    ) -> threading.Thread:
        """Create an unstarted thread for exception-contained fluid listening.

        Args:
            stop_event: Optional cancellation event; a fresh event is created
                when omitted.
            check_callback: Accumulated-text callback forwarded to
                ``listen_fluid``.
            n_transcripts: Successful chunks between callback checks.
            silence_duration: Fluid listening silence timeout in seconds.

        Returns:
            Non-daemon Thread ready for the caller to start.

        Notes:
            Unexpected failures print a traceback and reset optional face
            feedback rather than propagating to the creating thread.
        """
        if stop_event is None:
            stop_event = threading.Event()

        def safe_listen_fluid(*args: Any, **kwargs: Any) -> None:
            """Invoke fluid listening and contain failures at the thread boundary.

            Args:
                *args: Positional arguments forwarded to ``listen_fluid``.
                **kwargs: Keyword arguments forwarded to ``listen_fluid``.

            Returns:
                None. Failures are logged and optional face feedback is reset.
            """
            try:
                self.listen_fluid(*args, **kwargs)
            except Exception as e:
                print(f"[Hearing] Critical exception in listen_fluid thread: {e}")
                import traceback
                traceback.print_exc()
                if getattr(self, 'face', None):
                    self.face.feedback_state = None
                    if hasattr(self.face, 'set_reading_status'):
                        self.face.set_reading_status("idle")

        return threading.Thread(
            target=safe_listen_fluid,
            args=[stop_event, check_callback, n_transcripts, silence_duration],
        )

    def run_hearing(self) -> None:
        """Clear captured audio and run a threaded listening session to completion.

        Returns:
            None. Results remain available in ``self.texts`` and through
            ``get_full_audio``.

        Notes:
            Starting and immediately joining a worker makes this convenience
            method blocking. Existing recognized text is not cleared, and the
            ordinary listen loop's backend-specific termination rules apply.
        """
        self.clear_audio_buffer()
        hearing_thread = self.hearing_thread()
        hearing_thread.start()
        hearing_thread.join()


# --- Standalone microphone smoke test ----------------------------------------

if __name__ == "__main__":
    # Requires the configured backend dependencies, model assets, and an input
    # device. The phrase list is used for constrained Vosk recognition.
    hearing = Hearing(verbose=True)
    hearing.words = '["show group one", "show group two", "show group three", "done gigi"]'
    hearing.run_hearing()
    print(hearing.texts)
    print('Done!')
