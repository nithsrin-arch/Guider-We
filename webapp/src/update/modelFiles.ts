/**
 * The trained indoor + outdoor vision model, served by the website from this
 * repository so it can be installed on the robot over Bluetooth.
 */
import onnxUrl from '../../../Resources/guide_vision.onnx?url';
import labelsUrl from '../../../Resources/guide_vision.labels.json?url';

export const MODEL_FILES: { path: string; url: string }[] = [
  { path: 'Resources/guide_vision.labels.json', url: labelsUrl },
  { path: 'Resources/guide_vision.onnx', url: onnxUrl },
];
