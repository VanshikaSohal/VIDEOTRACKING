
// Add these image files to public/assets/: fig2_kf_pipeline.png,
// fig3_diffmot_architecture.png, fig4_botsort_pipeline.png, pedestrian_plotkf.png,
// pedestrian_plotdf.png, pedestrian_plotbf.png, tracking_kf.png (optional),
// tracking_botsort.png (optional).
const assets = {
  kalmanPipeline: "fig2_kf_pipeline.png",
  diffmotPipeline: "fig3_diffmot_architecture.png",
  botsortPipeline: "fig4_botsort_pipeline.png",
  kalmanCurve: "pedestrian_plotkf.png",
  diffmotCurve: "pedestrian_plotdf.png",
  botsortCurve: "pedestrian_plotbf.png",
  kalmanExample: "tracking_kf.png",
  botsortExample: "tracking_botsort.png",
};

const trackers = ["Kalman Filter", "DiffMOT", "BoTSORT+FastReID"];
const metrics = ["HOTA", "DetA", "AssA", "LocA", "MOTA", "MOTP", "IDF1"];

const overview = {
  title: "Multi-Object Tracking on MOT17 based on Kalman Filters, Diffusion Models, and Appearance Embeddings",
  authors: "Vanshika Sohal",
  abstract:
    "This project compares a constant-velocity Kalman Filter, DiffMOT, and BoTSORT with FastReID on seven unique MOT17 sequences. All trackers use the same pre-computed YOLOv8n detections, isolating the effects of motion prediction and data association.",
  sequences: ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09", "MOT17-10", "MOT17-11", "MOT17-13"],
};

const pipelineData = {
  "Kalman Filter": {
    image: assets.kalmanPipeline,
    ratio: "kf",
    alt: "Kalman Filter tracking pipeline diagram",
    caption: "",
    steps: [
      ["YOLOv8n detections", "Pre-computed person detections are passed to the tracker."],
      ["Kalman filter predict", "A constant-velocity model predicts each existing track's next state."],
      ["IoU cost matrix", "Pairwise detection-to-track cost is C = 1 - IoU."],
      ["Hungarian algorithm", "A globally optimal assignment is found for the supplied cost matrix."],
      ["State update / track management", "Matched tracks are updated; unmatched tracks are retained or removed based on missed frames."],
      ["Track output", "The resulting track identities and boxes are written as tracker output."],
    ],
    uses: [
      ["State", "x = [u, v, s, r, u', v', s'] (center, area, aspect ratio, velocities)"],
      ["Motion", "Constant velocity"],
      ["Association", "Single-stage IoU cost; no appearance features"],
      ["Track lifetime", "Tracks end after T_lost missed frames"],
    ],
  },
  DiffMOT: {
    image: assets.diffmotPipeline,
    ratio: "diffmot",
    alt: "DiffMOT architecture diagram",
    caption: "DiffMOT pipeline for diffusion models",
    steps: [
      ["YOLOv8n detections", "Pre-computed person detections are provided to the motion and association stages."],
      ["D2MP", "The Denoising Diffusion Motion Predictor samples from N(0,I), conditioned on the past trajectory."],
      ["Two-stage association", "High-confidence detections are matched first; low-confidence detections are then matched by IoU."],
      ["Tracks", "The associated detections produce the track output."],
    ],
    uses: [
      ["Motion", "M_f = B_f - B_(f-1)"],
      ["Forward process", "M_(f,t) = M_(f,0) + t*c + sqrt(t)*z"],
      ["Sampling", "One-step sampling"],
      ["Association", "ByteTrack-style two stage; no appearance features"],
    ],
  },
  "BoTSORT+FastReID": {
    image: assets.botsortPipeline,
    ratio: "botsort",
    alt: "BoTSORT with FastReID pipeline diagram",
    caption: "BoTSORT pipeline",
    steps: [
      ["YOLOv8n detections", "Pre-computed detections are sent to the appearance and tracking stages."],
      ["FastReID embeddings", "FastReID SBS-S50 (ResNeSt50) produces an appearance embedding for each detection."],
      ["Kalman filter + CMC", "An 8D box-and-velocity state is combined with sparse optical flow and RANSAC camera motion compensation."],
      ["Fused cost", "The association cost is C = min(d_iou, d_cos)."],
      ["Two-stage Hungarian", "Hungarian assignment is applied in two stages."],
    ],
    uses: [
      ["State", "[xc, yc, w, h, vx, vy, vw, vh]"],
      ["Appearance EMA", "e_i^k = 0.9*e_i^(k-1) + 0.1*f_i^k"],
      ["Camera motion", "Sparse optical flow + RANSAC"],
      ["Association", "Fused IoU and cosine distances; two-stage Hungarian"],
    ],
  },
};

const parameterGroups = [
  {
    title: "YOLOv8n detections",
    rows: [
      ["Weights", "yolov8n.pt (COCO pretrained)", true],
      ["Confidence", "0.30", true],
      ["NMS IoU", "0.45", true],
      ["Image size", "1280", true],
      ["Class", "person only", true],
    ],
  },
  {
    title: "BoTSORT",
    rows: [
      ["track_high_thresh", "0.3", true],
      ["track_low_thresh", "0.05", true],
      ["new_track_thresh", "0.25", true],
      ["track_buffer", "30", true],
      ["match_thresh", "0.8", true],
      ["proximity_thresh", "0.5", true],
      ["appearance_thresh", "0.25", true],
      ["EMA alpha", "0.9", true],
      ["cmc_method", "sparseOptFlow", true],
      ["ReID weights", "mot17_sbs_S50.pth", true],
    ],
  },
  {
    title: "Environment and evaluation",
    rows: [
      ["GPU", "NVIDIA RTX 3050 6GB"],
      ["Python (YOLOv7 subproject tested)", "3.7.13"],
      ["PyTorch", "2.5.1"],
      ["CUDA", "12.1"],
      ["Evaluator", "TrackEval"],
      ["Metrics", "HOTA, DetA, AssA, LocA, MOTA, MOTP, IDF1"],
    ],
  },
];

const summaryResults = {
  HOTA: ["42.02", "33.61", "43.61"],
  DetA: ["38.60", "39.44", "40.11"],
  AssA: ["46.20", "29.07", "47.92"],
  LocA: ["83.11", "82.46", "82.45"],
  MOTA: ["42.42", "40.90", "40.83"],
  MOTP: ["81.18", "80.61", "80.53"],
  IDF1: ["50.71", "37.74", "52.66"],
};

const sequenceResults = {
  "Kalman Filter": [
    ["02", "31.30", "24.96", "39.66", "84.13", "28.31", "81.69", "36.28"],
    ["04", "46.77", "42.45", "51.84", "84.42", "46.69", "82.81", "56.64"],
    ["05", "35.95", "35.01", "37.33", "77.16", "30.48", "75.30", "46.13"],
    ["09", "47.53", "55.29", "41.03", "83.79", "63.14", "82.19", "57.42"],
    ["10", "33.18", "38.60", "28.78", "79.63", "44.86", "76.61", "42.18"],
    ["11", "51.91", "51.13", "52.89", "84.80", "52.36", "84.09", "59.87"],
    ["13", "35.21", "28.50", "43.90", "80.72", "34.38", "77.45", "46.00"],
    ["Avg", "42.02", "38.60", "46.20", "83.11", "42.42", "81.18", "50.71"],
  ],
  DiffMOT: [
    ["02", "26.62", "26.78", "26.95", "83.70", "28.49", "81.26", "29.83"],
    ["04", "30.49", "41.44", "22.75", "84.13", "44.04", "82.55", "33.48"],
    ["05", "28.85", "38.50", "22.14", "76.35", "25.00", "74.70", "34.33"],
    ["09", "43.71", "54.00", "35.67", "82.77", "62.14", "81.50", "50.51"],
    ["10", "36.67", "42.39", "32.01", "78.73", "46.83", "75.83", "46.09"],
    ["11", "48.46", "50.01", "47.30", "84.53", "46.50", "84.18", "52.92"],
    ["13", "32.32", "32.99", "32.11", "79.95", "36.57", "76.88", "37.62"],
    ["Avg", "33.61", "39.44", "29.07", "82.46", "40.90", "80.61", "37.74"],
  ],
  "BoTSORT+FastReID": [
    ["02", "31.94", "26.28", "39.38", "83.40", "25.20", "81.32", "37.54"],
    ["04", "48.13", "43.95", "53.09", "83.86", "47.10", "82.15", "58.65"],
    ["05", "40.15", "39.08", "41.88", "76.54", "27.21", "74.76", "49.93"],
    ["09", "43.44", "47.87", "39.59", "83.04", "45.39", "81.60", "51.03"],
    ["10", "40.41", "41.68", "39.39", "79.00", "44.79", "75.91", "51.54"],
    ["11", "49.68", "49.64", "49.97", "84.60", "45.39", "84.20", "54.37"],
    ["13", "39.49", "33.64", "46.84", "80.30", "38.08", "77.17", "51.69"],
    ["Avg", "43.61", "40.11", "47.92", "82.45", "40.83", "80.53", "52.66"],
  ],
};

const curveFigures = [
  { tracker: "Kalman Filter", src: assets.kalmanCurve, alt: "TrackEval metric curves for Kalman Filter", caption: "" },
  { tracker: "DiffMOT", src: assets.diffmotCurve, alt: "TrackEval metric curves for DiffMOT", caption: "" },
  { tracker: "BoTSORT+FastReID", src: assets.botsortCurve, alt: "TrackEval metric curves for BoTSORT+FastReID", caption: "" },
];

const glossaryItems = [
  ["HOTA", "Higher Order Tracking Accuracy balances detection and association quality across localization thresholds."],
  ["DetA", "Detection Accuracy measures whether objects are detected and localized."],
  ["AssA", "Association Accuracy measures whether detections are linked to the correct trajectories."],
  ["LocA", "Localization Accuracy measures the localization quality of matched detections."],
  ["MOTA", "Multiple Object Tracking Accuracy combines false negatives, false positives, and identity switches."],
  ["MOTP", "Multiple Object Tracking Precision measures the alignment quality of matched detections."],
  ["IDF1", "Identity F1 score measures identity-consistent detection and association."],
  ["ReID", "Re-identification uses appearance features to recognize the same object across frames."],
  ["IoU", "Intersection over Union measures overlap between two boxes."],
  ["Hungarian algorithm", "An assignment algorithm that finds the minimum-cost matching for a cost matrix."],
  ["CMC", "Camera Motion Compensation adjusts track motion estimates for camera movement."],
  ["EMA", "Exponential Moving Average smooths appearance embeddings over time."],
  ["D2MP", "Denoising Diffusion Motion Predictor; DiffMOT's diffusion-based motion prediction module."],
];

const references = [
  "Kalman, R. E. (1960). A New Approach to Linear Filtering and Prediction Problems.",
  "Kuhn, H. W. (1955). The Hungarian Method for the Assignment Problem.",
  "Bewley et al. (2016). Simple Online and Realtime Tracking (SORT).",
  "Wojke et al. (2017). Simple Online and Realtime Tracking with a Deep Association Metric.",
  "Milan et al. (2016). MOT16: A Benchmark for Multi-Object Tracking.",
  "Zhang et al. (2020). FairMOT: On the Fairness of Detection and Re-Identification in Multiple Object Tracking.",
  "Luiten et al. (2021). HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking.",
  "Zhang et al. (2022). ByteTrack: Multi-Object Tracking by Associating Every Detection Box.",
  "Aharon et al. (2022). BoT-SORT: Robust Associations Multi-Pedestrian Tracking.",
  "Lv et al. (2024). DiffMOT: A Real-time Diffusion-based Multiple Object Tracker.",
  "Zhang et al. (2020). ResNeSt: Split-Attention Networks.",
  "He et al. (2020). FastReID: A Pytorch Toolbox for General Instance Re-identification.",
  "Fischler and Bolles (1981). Random Sample Consensus: A Paradigm for Model Fitting.",
  "Zhang et al. (2021). Multiple Object Tracking: A Literature Review.",
  "Sun et al. (2020). StrongSORT: Make DeepSORT Great Again.",
  "Luiten et al. TrackEval: A Benchmarking and Evaluation Toolkit for Multi-Object Tracking.",
];

window.MOT17Data = {
  assets, trackers, metrics, overview, pipelineData, parameterGroups,
  summaryResults, sequenceResults, curveFigures, glossaryItems, references,
};
