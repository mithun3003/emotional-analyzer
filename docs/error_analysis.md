# MELD Model Evaluation & Error Analysis

## 1. Overall Test Set Performance

### Best Checkpoint (Epoch 24, Seed 42)
- **Accuracy**: 0.605
- **Weighted Precision**: 0.6068
- **Weighted Recall**: 0.605
- **Weighted F1**: 0.6047
- **Macro F1**: 0.4258

### 3-Seed Mean ± Std (Seeds 42, 43, 44)
- **Accuracy**: 0.6061 ± 0.0013
- **Weighted Precision**: 0.6136 ± 0.006
- **Weighted Recall**: 0.6061 ± 0.0013
- **Weighted F1**: 0.6082 ± 0.003
- **Macro F1**: 0.4315 ± 0.0053

## 2. Per-Class Breakdown

| Emotion | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **anger** | 0.5147 | 0.458 | 0.4847 | 345 |
| **disgust** | 0.2295 | 0.2059 | 0.2171 | 68 |
| **fear** | 0.1071 | 0.12 | 0.1132 | 50 |
| **joy** | 0.5375 | 0.6244 | 0.5777 | 402 |
| **neutral** | 0.7542 | 0.7548 | 0.7545 | 1256 |
| **sadness** | 0.3084 | 0.3365 | 0.3218 | 208 |
| **surprise** | 0.5617 | 0.4698 | 0.5116 | 281 |

## 3. Most Common Misclassification Patterns

| True Emotion | Predicted As | Misclassified Count | Rate Within True Class | Likely Cause |
|---|---|---|---|---|
| neutral | joy | 100 | 7.96% | Class-weighted CE loss penalizes neutral under-prediction; neighboring emotional turns bleed via graph. |
| neutral | sadness | 90 | 7.17% | Class-weighted CE loss penalizes neutral under-prediction; neighboring emotional turns bleed via graph. |
| joy | neutral | 81 | 20.15% | Dominant neutral class prior and missing audio/video prosody in test split. |
| anger | neutral | 70 | 20.29% | Dominant neutral class prior and missing audio/video prosody in test split. |
| sadness | neutral | 67 | 32.21% | Dominant neutral class prior and missing audio/video prosody in test split. |
| surprise | neutral | 51 | 18.15% | Short colloquial interjections ('Oh', 'Really?') ambiguous without vocal pitch shift. |
| surprise | joy | 48 | 17.08% | Dominant neutral class prior and missing audio/video prosody in test split. |
| neutral | anger | 44 | 3.50% | Class-weighted CE loss penalizes neutral under-prediction; neighboring emotional turns bleed via graph. |

## 4. Concrete Error Analysis (Sample Test Utterances)

| Dialogue | Speaker | Utterance | True Label | Predicted Label | Likely Reason |
|---|---|---|---|---|---|
| #0 | Rachel | "Oh. That’s so Monica can keep track. That way if one on them is missing, she can be like, ‘Where’s number 27?!’" | **anger** | **neutral** | Neutral class dominance or subtle affective phrasing without strong sentiment keywords. |
| #1 | Joey | "Let's—  I was just—yeah, right." | **joy** | **neutral** | Neutral class dominance or subtle affective phrasing without strong sentiment keywords. |
| #2 | Rachel | "Ross, didn't you say that there was an elevator in here?" | **neutral** | **surprise** | Class-weighted loss over-sensitive to emotional words or neighboring expressive context. |
| #2 | Ross | "Uhh, yes I did but there isn't. Okay, here we go." | **sadness** | **neutral** | Neutral class dominance or subtle affective phrasing without strong sentiment keywords. |
| #2 | Ross | "Okay, go left. Left! Left!" | **surprise** | **neutral** | Neutral class dominance or subtle affective phrasing without strong sentiment keywords. |
| #2 | Ross | "Oh okay, lift it straight up over your head!" | **anger** | **joy** | Conversational sarcasm/pragmatics ambiguity in text-only test features (missing audio/video). |
| #2 | Ross | "Straight up over your head!" | **anger** | **joy** | Conversational sarcasm/pragmatics ambiguity in text-only test features (missing audio/video). |
| #3 | Ross | "No wait, look. Look! I'm sorry, it's just I've never even" | **fear** | **sadness** | Rare minority class (<3% train support) with limited lexical training coverage. |
| #3 | Ross | "Yes but too me he's just, man." | **neutral** | **sadness** | Class-weighted loss over-sensitive to emotional words or neighboring expressive context. |
| #3 | Steve | "Okay, fine, whatever. Welcome to the building." | **anger** | **neutral** | Neutral class dominance or subtle affective phrasing without strong sentiment keywords. |
| #3 | Ross | "Ugh, can you believe that guy!" | **disgust** | **surprise** | Rare minority class (<3% train support) with limited lexical training coverage. |
| #4 | Monica | "What?" | **neutral** | **surprise** | Very short utterance; lacks lexical context and relies on missing vocal/facial cues. |
| #4 | Phoebe | "Oh no wait, oh no, the elastic on my underwear busted." | **neutral** | **surprise** | Class-weighted loss over-sensitive to emotional words or neighboring expressive context. |
| #4 | Joey | "Oh my God! I overslept! I was supposed to be on the set a half an hour ago! I gotta get out of here!" | **fear** | **anger** | Rare minority class (<3% train support) with limited lexical training coverage. |
| #5 | Chandler | "You’re coming on to the entire room!  I’m Chandler." | **anger** | **neutral** | Neutral class dominance or subtle affective phrasing without strong sentiment keywords. |

## 5. Confusion Matrices

![Confusion Matrix](../outputs/figures/confusion_matrix.png)

![Normalized Confusion Matrix](../outputs/figures/confusion_matrix_normalized.png)

---
> **Disclaimer**: Decision-support information only. Not a diagnosis or a replacement for a qualified mental-health professional.