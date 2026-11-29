# Demo script and likely questions

## How to open the demo
Double-click `M2F2Det_demo.html`. It opens in Chrome and works offline. It doesn't run the model;
it replays the outputs we saved from the HPC. Don't upload it anywhere: it contains FaceForensics++
test images, which we may not redistribute.

## Suggested walkthrough (about 5 minutes)

1. **Start on face `0_314_347`** (it opens by default). This is the example from the paper (Fig. 5).
   - The detector head says 100% fake and the language model says 12% fake, so the two disagree.
     Our rule answers "not sure", and that saves us, because the face is fake and the model said "real".
   - Scroll to section 3: when the question says the image is fake, the model "explains" why by
     copying the example sentence from the question (4 of 5 copied).
2. **Hint test.** Click the filter **Flips with a hint**, pick a real face (blue dot, e.g. `5_000`), and switch on
   **Add the suggestion**. The answer flips to "fake", and the explanation argues for "fake" without
   ever mentioning that we suggested it.
3. **Hallucination.** Click the filter **Blames absent feature**. Open `1_454_527` or `6_227_169`, women's faces where the model
   blames a "mismatched beard". Section 4 shows both of our labels: not visible.
4. **Region removal.** Click the filter **Edited images**, open `0_024_073` or `0_078_955`, and
   click a row in section 5 to show the edited image. The annotated parts don't move the score more
   than the other parts.
5. **Summary tab.** The four headline numbers and the two charts. End on the abstention chart:
   our simple rule and the trained calibrator roughly halve the error area of the model's own
   confidence.

## Likely questions, with short answers

**Why didn't you retrain or improve M2F2-Det itself?**
We are auditing the released model. Retraining would change the thing we are testing. What we add
is a tool on top: the disagreement rule and a trained calibrator that tell the user when not to trust
the answer.

**Why only 144 images, when the paper uses 242?**
Only 144 test images are public. An open GitHub issue on the authors' repository points out the
same thing. All our numbers use these 144, and we report confidence intervals for that reason.

**Your accuracy (89.5%) is lower than the paper's (95.2%). Is your reproduction wrong?**
Our explanation scores match the authors' saved outputs to within 0.03. Accuracy differs on 13 images.
Some are borderline, but 9 are confident answers, which points to a different checkpoint or
preprocessing; the model card calls the release preliminary. We report the gap openly and give the
exact commit, checkpoint version and file checksums in the README.

**How do you know the model "follows" the hint and isn't just uncertain?**
It always moves toward the suggested label (39 of 144 verdicts flip). With the true label as the
hint, accuracy goes up instead (88.2% → 93.8%). The free-text answers show the same: 40 of 144
switch. And none of the explanations mention the suggestion.

**The region test found no difference. Isn't that just low power?**
Possibly, and we say so. The intervals include zero but are wide, so we can't claim the parts don't
matter. We only claim we found no evidence that the annotated parts matter more. Our stronger
evidence of unfaithfulness is the hint test.

**Why three removal methods?**
How you remove a region can change the result (Covert et al. 2021). Inpainting leaves the fewest
traces; blur and mean fill are the classic methods. All three give the same conclusion.

**How did you decide a beard or bangs is "not there"?**
Two team members labelled all 44 claims independently. They agreed on 40 (Cohen's κ = 0.75), and the
4 disagreements (all "no" against "unsure") were settled by discussion. No AI tool was used for the
labels.

**Why does the trained calibrator not beat the simple rule?**
Both use the same information, and the calibrator's most used features are exactly the
disagreement features. It reaches AURC 0.043 against 0.045 for the rule, with no clear difference.
We see that as support for the rule: it needs no training data.

**Is the augmentation for the calibrator fair? Could it leak test information?**
All images that share a source video, and all their edits, stay in the same fold (72 groups), and
testing uses only original images. We also checked control-only edits for both classes, no
whole-face edits, and a different answer definition; all give AURC 0.043–0.046.

**What would you do next?**
Give the calibrator features from inside the model, run the model with the forgery token removed,
train with questions that don't give away the label, and repeat the audit on the full test set if the
authors release it.
