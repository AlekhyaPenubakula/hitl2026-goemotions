# Human-in-the-loop sentiment classification on GoEmotions

Course project for Human-in-the-Loop ML (HSBI, WiSe 2026/27).
Author: Alekhya Penubakula.

A model reads a Reddit comment and decides if it is positive, negative, ambiguous or neutral. In this project I look at where a human can help such a system. Deliverable 1 is about active learning: which comments should a human label first?

## Data
I use GoEmotions (Demszky et al., 2020), the official train, dev and test files. The 27 emotions are mapped to four sentiment classes with the groups given by the dataset. Comments with emotions from different groups are removed. After cleaning there are 39,861 train and 4,963 dev comments. The test file is not used yet.

The files are in `data/`. They can be downloaded again with `python download_data.py`. The data is under the Apache 2.0 licence according to the dataset page on Hugging Face.

## Install and run
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```
Then open the notebook and run all cells. The full run takes more than an hour. The results are already saved in the notebook.

## Deliverables
- Deliverable 1, active learning: [deliverables/01_active_learning.ipynb](deliverables/01_active_learning.ipynb)

The folder `notebooks/` has my work on the data and the baseline model.

## Deliverable 1: result
Macro-F1 on dev, mean of 10 runs. The model trained with all labels gets 0.592.

| strategy | 200 labels | 1000 labels | 2000 labels |
|---|---|---|---|
| random | 0.337 | 0.444 | 0.488 |
| least confidence | 0.326 | 0.438 | 0.485 |
| margin | 0.342 | 0.452 | 0.495 |
| entropy | 0.325 | 0.440 | 0.486 |
| farthest-first | 0.350 | 0.449 | 0.477 |
| k-means | 0.344 | 0.450 | 0.481 |
| relative representativeness | 0.334 | 0.450 | 0.487 |
| uncertainty + diversity | 0.336 | 0.448 | 0.495 |

No strategy is clearly better than random. The best ones are about 0.007 higher, and the spread between runs is about 0.013. The notebook has the learning curves, the discussion and the limitations.

## Use of AI
I used Claude (Anthropic) to help with planning the project, writing the code and drafting the text. I followed the lectures and the labs of the course for the methods. I ran the code myself, checked the results and edited the text.

## Reference
Demszky, D., Movshovitz-Attias, D., Ko, J., Cowen, A., Nemade, G., Ravi, S. (2020). GoEmotions: A Dataset of Fine-Grained Emotions. ACL 2020.