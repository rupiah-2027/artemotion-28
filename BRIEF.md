# SemEval-2027 Brief: Task 12 (ArtEmotion-28)

**Thursday, Dec 10:** Review what I've run and agree on what we need before the first submission deadline.

## What we're predicting

[ArtEmotion-28](https://github.com/artemotion-28/artemotion-28) uses WikiArt paintings and responses from native speakers of 28 languages. The same painting can draw very different reactions. In the [organizers' example](README.md#st2-cross-cultural-sentiment-divergence-prediction), all five English-speaking annotators reacted positively to *Children Sleeping*. None of the five Swahili-speaking annotators did.

- **Subtask 1: Caption emotion.** Predict one of eight emotions. Submit one run with captions alone and one with captions and paintings. The ranking uses the image-and-text run. Its score, macro F1, balances wrong and missed predictions and gives equal weight to emotions and languages.
- **Subtask 2: Responses across languages.** Use the painting and the responses shown for other languages to predict the share of positive responses in the target language. The score, log loss, penalizes confident predictions that disagree with the observed responses. Lower is better.
- **Subtask 3: Responses from the painting alone.** Predict the same positive share using only the painting and target language. The main score checks how well the predictions match differences between languages for the same painting.

## What I've done

- **Subtask 1 submission rehearsal passed.** On Dec 2, [Codabench scored](analysis/out/st1_dev_8k_1epoch_codabench.md) the text-only run at **0.553** and the image-and-text run at **0.188**. Both passed the checks that swap paintings to test whether each run uses the image as intended. The runs had different training budgets, so the gap does not tell us whether images help.
- **Image descriptions hurt in our test.** In the [Molmo experiment](analysis/out/molmo_visual_captions_s42_st1.md), adding a generated description of the correct painting scored worse than using the human caption alone. It still beat adding a description of the wrong painting.
- **A second image approach ran.** The [DINOv3 comparison](analysis/README.md#test-the-dinov3-image-prior) produced a development file but did not meet our criteria for another upload. **TODO: confirm** which check it missed from the full run reports.
- **Subtask 3 can be rehearsed next.** The [comparison and file checker](analysis/README.md#st3-clip-development-comparison) are ready. **TODO: confirm** the new model's score and whether its submission file passes the check.

## Priorities for Thursday

1. Rehearse Subtask 3 first. Keep the organizer's image model as a fallback. Compare it with our smaller model on the same paintings.
2. Get the full DINOv3 results before choosing another Subtask 1 experiment. If we revisit generated descriptions, test giving the existing descriptions less weight before generating more.
3. For Subtask 2, check where we stand. Start with the [reference model](baselines/st2/README.md) and a version that uses all available language responses before testing what the image adds.

## Deadlines

- **Jan 10, 2027:** Subtask 3 test files arrive.
- **Jan 16, 23:59 UTC:** Subtask 3 submissions lock.
- **Jan 17:** Subtask 1 and 2 test files arrive.
- **Jan 31:** Subtask 1 and 2 evaluations close.
- **February, tentative:** System paper due. **TODO: confirm** the exact date.

See the [official schedule](https://github.com/artemotion-28/artemotion-28#important-dates).

## 30-second summary

- Task 12 predicts how people across languages respond to paintings.
- Our first Subtask 1 development submission passed both checks.
- Adding generated image descriptions hurt in our test.
- Rehearse Subtask 3 first. It locks Jan 16.
- Subtasks 1 and 2 close Jan 31.
