# The methods in simple words

For each method: what it does, why it is used, where it can go wrong, where the code is.

## 1. Portfolio as a regression

Asking "which weights give the highest Sharpe ratio?" is the same as regressing the number 1 on the returns: find weights so that the
portfolio pays as close to a constant 1 as possible (Britten-Jones 1999). A portfolio that pays the same every month has no risk. This
trick turns portfolio choice into a prediction problem, so every machine learning tool can be used on it. All stock-level models here use the loss
$(1-R_t)^2$, where $R_t$ is the return of the portfolio the model chooses. The machine is trained on the final goal, not on forecasting each stock.

## 2. Ridge and empirical Bayes

*Ridge* pulls all weights towards zero. The Bayesian reading: before looking at data I believe that weights are probably small. The question is
always how strong the pull should be. *Empirical Bayes* lets the data answer: choose the strength under which the data you saw would have been
most likely. Nothing outside the window is needed, and no validation sample is lost.

*Theory as a prior* changes one thing: weights are pulled towards the theory portfolio instead of towards zero.

Danger: the method believes what you tell it about noise. With a bad covariance matrix it thinks noise is signal. This is what went wrong in the first run.
Code: `estimators.py`, functions `eb_fit`, `ridge`, `anchored_eb`.

## 3. Repairing a covariance matrix

With 200 predictors and 240 months, some combinations of predictors look riskless by pure chance. An optimiser loves them and puts huge weights there.
Repair: build the combinations on 90% of the months, measure their risk on the other 10%, repeat ten times, and use the honest risk. The directions stay, only their
risks change. Code: `cv_covariance`.

## 4. Theory first, machine second (residual learning)

Fit the simple economic model. Take what it does not explain. Let the machine learn only that. The machine starts with an easier problem, and if it finds nothing
you still have the economic model. Francke and van de Minne repeat the two steps until nothing changes. In boosted trees this is natural, since each tree already learns from the
errors of the previous ones: theory is simply tree number zero. Code: `alternate` for the linear case, part `trees` in `06_stock_level.py`, mode `anchored` in `nets.py`.

## 5. Teach theory first, then real data (transfer learning)

First train the network to copy the theory portfolio. Then continue training on real returns and stop early. The network begins with sensible habits and changes them
only as far as the data push it. Stopping early plays the role of the prior: few steps mean much trust in theory. Code: mode `pretrained` in `nets.py`.

## 6. Random features and the "virtue of complexity"

Take the 93 characteristics, mix them with random numbers, pass them through sine and cosine, and use the results as new predictors. Do it 10,000 times. Only the last step,
a ridge regression, is learned. This behaves like a very wide neural network but has an exact solution. Old advice says that 10,000 predictors with 120 months must overfit.
Kelly, Malamud and Zhou show that with ridge, large models can be better than medium ones. Our curve shows the same: 0.65 with 10 features, 1.35 with 10,000.
Code: `RFF`, `dual_ridge` in `stock.py`. With more features than months the ridge problem is solved in the space of months, a 120 by 120 matrix.

## 7. Neural network for portfolios

Three layers (32, 16, 8). Input: the characteristics of one stock. Output: its portfolio weight. Every stock is judged on its own. Several networks with different random starts are averaged,
because one network depends a lot on luck. Code: `MLP`.

## 8. Transformer

The idea behind language models. In a network each stock is judged alone. In a transformer the stocks first look at each other: for each stock, *attention* computes which other stocks
matter for it now and mixes their information in. A cheap stock may mean something different in a month in which everything is cheap. The text is replaced by a list of stocks,
words by stocks, and there is no order. Kelly, Kuznetsov, Malamud and Xu use it for asset pricing. Ours is a small version with one block and two attention heads.
Code: `Transformer`.

## 9. Sign constraint in trees

A tree split on a characteristic is allowed only if the prediction moves in the published direction. LightGBM has several ways to do this; only the "basic" one is exact in all cases.

## 10. Is the Sharpe ratio difference real?

*Ledoit and Wolf (2008)*: a test for the difference of two Sharpe ratios that allows for fat tails and for good and bad times that last.
*Block bootstrap*: rebuild history from random blocks of six months and see how often such a difference appears by chance.
*Placebo*: replace the theory by a coin toss. If the coin toss works as well, it was not the theory.
*Barendse and Cheng (2026)*: a portfolio built from estimated forecasts has a Sharpe ratio that is itself distorted by the estimation error. They derive a correction. On our boosted trees it lowers
the Sharpe ratio from 0.88 to 0.74. For the theory-only portfolio the corrected variance is negative and no estimate exists, a problem the authors also report. Code: `debiased.py`.
