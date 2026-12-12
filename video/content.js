// Narration script: the single source for slides.html, recorder.html,
// render.py (timing + captions) and script.md.
// Edit the text here if you change what you say; animation cues are tied to
// phrases in this text, so keep the quoted cue phrases in slides.html intact.
window.NARRATION = [
  {
    "id": "title",
    "section": "Intro",
    "text": "Hi, we're Bohan, Bingda, and Yangzhen, presenting machine unlearning by matching held-out behavior."
  },
  {
    "id": "problem",
    "section": "Motivation",
    "text": "Sometimes a model must forget training data, say when a user withdraws consent. The gold standard, Retrain, retrains from scratch without that data, but it's expensive. Unlearning seeks a cheap update that behaves like Retrain."
  },
  {
    "id": "observation",
    "section": "Motivation",
    "text": "How does Retrain treat deleted images? On CIFAR-10, the original model gets them all right. Retrain still gets 95% right, like test images, just less confidently: to Retrain, they're simply unseen. So instead of forcing wrong labels, we match the confidence of unseen data."
  },
  {
    "id": "matching",
    "section": "Method",
    "text": "We measure confidence by the true-class log-odds. Within each class, we rank deleted images by the original model's score, and give each the score of a held-out image at the same percentile. So a deleted cat at the 20th percentile gets the confidence of the 20th-percentile held-out cat."
  },
  {
    "id": "calibration",
    "section": "Method",
    "text": "One catch: the original model saw 10% more data, so on hard unseen images it's more confident than Retrain, by about half a log-odd. So we lower the targets, by a constant offset or a measured correction curve."
  },
  {
    "id": "finetune",
    "section": "Method",
    "text": "We then fine-tune for ten epochs instead of 182: cross-entropy on retained images, plus a squared loss pulling deleted images to their targets. Forget batches come every ninth step, so retain steps can't undo the forgetting, and the learning rate decays to zero."
  },
  {
    "id": "evaluation",
    "section": "Results",
    "text": "We use four standard metrics: forget error, retain and test accuracy, and a membership-inference rate. The goal is to match Retrain, so we report the average gap over twelve frozen test runs."
  },
  {
    "id": "results",
    "section": "Results",
    "text": "Our best variant lands 0.34 points from Retrain, versus 1.23 for the strong baseline SalUn, winning all twelve runs. Two independent Retrains differ by 0.18. On fresh splits, a constant offset does just as well, so new requests need no new retrain."
  },
  {
    "id": "caveat",
    "section": "Results",
    "text": "But a small gap isn't everything: our model and Retrain make similar numbers of mistakes, 245 versus 237, yet share only 76. Aggregate metrics hide this, and a stronger attack might tell them apart."
  },
  {
    "id": "conclusion",
    "section": "Wrap-up",
    "text": "In short: treat deleted data as unseen, calibrate the targets, and keep forgetting active to the end. Thanks for watching!"
  }
];
