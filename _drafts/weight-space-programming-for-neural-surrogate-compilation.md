---
layout: post
title: "Weight-Space Programming for Neural Surrogate Compilation"
permalink: /blog/weight-space-programming-for-neural-surrogate-compilation/
excerpt: "We asked Astra to construct neural networks that solve an ODE without training, then compared its networks with a trained baseline."
---

<link rel="stylesheet" href="{{ '/assets/weight-space-programming/post.css' | relative_url }}">
<script id="post-mathjax" defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js" integrity="sha384-KKWa9jJ1MZvssLeOoXG6FiOAZfAgmzsIIfw8BXwI9+kYm0lPCbC6yTQPBC00F1/L" crossorigin="anonymous"></script>

<div class="post-summary" id="tldr" markdown="1">

**<span aria-hidden="true">🤏</span> TL;DR**

We asked GPT-6 Astra to generate neural networks that simulate an ODE without training, and found it only achieved low mean error when it chose its own architectures, using $$\mathord{\approx} 70$$ times as many layers as standard trained neural networks.  When prompted to target the architecture we used for training, Astra-generated networks achieved test errors that were multiple orders of magnitude worse.

We analyzed the constructions Astra used and found that, for the networks it generated that matched trained neural network error, it had compiled an ODE solver into the model weights.

</div>

**Contents**

* Contents
{:toc}

<script src="{{ '/assets/weight-space-programming/appendix.js' | relative_url }}" defer></script>

The frontier models can finally [reason about weight space](https://rikiyat.github.io/blog/weight-space-programming/), and these recent improvements have piqued the interest of many.
The results looked promising enough that we considered using agent-generated weights as an approach in my research area: *neural surrogate compilation*.

Neural surrogate compilation is the process of converting programs into neural networks that approximate the behavior of those programs, and we call the resulting neural networks *neural surrogates*.
It sounds like a strange idea, but there are practical benefits; the three I always mention are wall-clock speedups, improved simulation accuracy, and gradient-based optimization.
Read [my group's survey paper](https://dl.acm.org/doi/10.1145/3486607.3486748) if you’re interested in how neural surrogates achieve these feats, because for the rest of the post, I’m going to assume you’re on board with the program.

<!-- Training neural surrogates usually means using gradient descent to learn the weights. So we started thinking: can agent-generated weights shortcut this process? -->

Before we begin in full, I want to put up a big disclaimer: **we’re not trying to achieve wall-clock speedups over the program we compile in this post**.  We’re going to look at a small-scale benchmark that serves as a microcosm of the setting where neural surrogates achieve speedups over programs, but the chief goal of this post is to assess the ability and cost-effectiveness of Astra for generating weights, a technique we'll refer to as *agentic compilation*.

## The Experiment {#the-experiment}

We asked GPT-6, GPT-6.2, and GPT-6.3 Astra to construct neural networks that approximate the solution of an ordinary differential equation (ODE).
<!-- Since Astra is expensive, and this is a mere blog post, we only evaluate on one benchmark: [the van der Pol oscillator](https://en.wikipedia.org/wiki/Van_der_Pol_oscillator): -->
We evaluate one benchmark: [the van der Pol oscillator](https://en.wikipedia.org/wiki/Van_der_Pol_oscillator):

$$
\dot{x}=v,\qquad \dot{v}=-x-\mu(x^2-1)v,
$$

where $$x$$ is the position and $$v$$ is the velocity.
This is a second-order ODE that is non-conservative and oscillatory with nonlinear damping.
It was originally created to model vacuum tube triode circuits in early radios.

<figure class="post-figure oscillator-figure" id="shape-of-motion">
  <div class="oscillator" data-oscillator role="group" aria-labelledby="oscillator-title" hidden>
    <strong class="oscillator-title" id="oscillator-title">Van der Pol Oscillator Visualization</strong>
    <div class="oscillator-instances" data-instances role="group" aria-label="Visible oscillator trajectories"></div>
    <div class="oscillator-chart">
      <canvas role="img" aria-label="Phase-space plot of position x horizontally and velocity v vertically. Colored dots show the five oscillators at the selected time."></canvas>
      <span class="oscillator-start" data-start aria-hidden="true"></span>
      <span class="oscillator-axis oscillator-axis-v" aria-hidden="true">Velocity \(v\)</span>
      <span class="oscillator-axis oscillator-axis-x" aria-hidden="true">Position \(x\)</span>
    </div>
    <div class="oscillator-start-info">
      <span>Drag the starting point to visualize the result of different initial conditions.</span>
      <output id="oscillator-start-state" aria-atomic="true">\(x_0 = {}\)<span data-start-x>1.50</span>, \(v_0 = {}\)<span data-start-v>0.00</span></output>
    </div>
    <div class="oscillator-controls">
      <button type="button" data-play>Play</button>
      <label class="oscillator-time">Time <input type="range" data-time min="0" max="5" step="0.005" value="0"></label>
      <output aria-live="off">\(t = {}\)<span data-clock>0.00 / 5.00</span></output>
    </div>
  </div>
  <img src="{{ '/assets/weight-space-programming/van-der-pol-oscillator.png' | relative_url }}" alt="Phase-space trajectories for the five van der Pol oscillator instances, plotted as velocity against position." width="1356" height="832" loading="lazy" decoding="async" data-oscillator-fallback>
  <figcaption>The five oscillators share an initial state, set by default to \(x = 1.5\) and \(v = 0\). The dashed box marks the benchmark’s initial-state domain. Arrows show the flow field at \(\mu = 0.430\).</figcaption>
</figure>
<script type="module" src="{{ '/assets/weight-space-programming/oscillator-plot.js' | relative_url }}"></script>

We generated five instances of the van der Pol oscillator by varying $$\mu$$:

$$\mu\in\{0.344,0.387,0.430,0.473,0.516\}.$$

The interface for the neural networks we construct is that each network takes an initial state $$(x,v)$$ and predicts the state five time units later.
We sampled initial states uniformly from $$[-2,2]^2$$.
More details in [Appendix A](#appendix-a).

### Methodology

We asked each version of Astra to construct the fastest ReLU MLP it could with validation MSE at most $$10^{-5}$$.
It had to compute the weights directly, without gradient descent, regression, or other numerical fitting, and it could ask us to evaluate up to five candidates per trial.
[Appendix C](#appendix-c) describes the selection rule and [Appendix D](#appendix-d) gives the prompts.

<!-- We ran three trials per value of $$\mu$$ for each Astra version. All 45 trials produced an eligible network. We froze the selections before evaluating them on the test set. GPT-6 met the target on 14 of 15 trials. GPT-6.2 and GPT-6.3 each met it on all 15. The one miss, at $$\mu=0.387$$, had a test MSE of $$4.5\times10^{-4}$$. We include it in the table. -->

{% include post-todo.html text="Describe full methodology (e.g., three trials) in an appendix." %}

We also timed two C implementations of the program that generates the reference answers. The original uses 1,000 steps of fourth-order Runge–Kutta (RK4). Then as a comparison point to the generated surrogates, we constructed an accuracy-matched version that uses the fewest steps while still achieving a test MSE $$\leq 10^{-5}$$ for all five values of $$\mu$$. It uses 14 steps. [Appendix F](#appendix-f) describes the timing protocol and how we selected the step count.

### Results

The results are that GPT-6 Astra satisfied the accuracy constraint in all but one trial we ran, and GPT-6.2 and GPT-6.3 Astra satisfied the accuracy constraint in all trials we ran!
<!-- -We timed these networks using a C runtime and, for reference, compared it to the run time of the C program we calculate MSE against.
-This program uses 1000 steps of fourth-order Runge-Kutta (RK4), so we also time a version that uses as few steps as possible while still clearing $$\leq 10^{-5}$$ test error
. -->
<!-- -The table below compares architecture size, held-out test MSE, and latency for the Astra networks and both C solver configurations[^rounding]. -->

{% include table-ranges.html %}

<figure class="post-figure" id="small-model-fastest-ciq-comparison">
  <div class="post-table" markdown="0">
    <table aria-labelledby="small-model-fastest-ciq-comparison-caption">
      <thead>
        <tr>
          <th scope="col">Model</th>
          <th scope="col">Hidden Layers</th>
          <th scope="col">Layer Width</th>
          <th scope="col">Allocated Parameters</th>
          <th scope="col">Test MSE</th>
          <th scope="col">Inference Latency (µs)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th scope="row">GPT-6 Astra</th>
          <td><button class="table-mean" type="button">260</button><span class="table-range">1–1.2k</span></td>
          <td><button class="table-mean" type="button">1.7k</button><span class="table-range">6.0–17k</span></td>
          <td><button class="table-mean" type="button">54k</button><span class="table-range">28k–86k</span></td>
          <td><button class="table-mean" type="button">\(38 \times 10^{-6}\)</button><span class="table-range">\((4.2\text{–}450) \times 10^{-6}\)</span></td>
          <td><button class="table-mean" type="button">16</button><span class="table-range">6.1–36</span></td>
        </tr>
        <tr>
          <th scope="row">GPT-6.2 Astra</th>
          <td>1</td>
          <td><button class="table-mean" type="button">530</button><span class="table-range">310–930</span></td>
          <td><button class="table-mean" type="button">2.7k</button><span class="table-range">1.5k–4.7k</span></td>
          <td><button class="table-mean" type="button">\(5.9 \times 10^{-6}\)</button><span class="table-range">\((2.1\text{–}9.7) \times 10^{-6}\)</span></td>
          <td><button class="table-mean" type="button">1.9</button><span class="table-range">1.4–2.6</span></td>
        </tr>
        <tr>
          <th scope="row">GPT-6.3 Astra</th>
          <td><button class="table-mean" type="button">9.3</button><span class="table-range">1–75</span></td>
          <td><button class="table-mean" type="button">300</button><span class="table-range">11–580</span></td>
          <td><button class="table-mean" type="button">2.0k</button><span class="table-range">960–5.0k</span></td>
          <td><button class="table-mean" type="button">\(8.1 \times 10^{-6}\)</button><span class="table-range">\((5.4\text{–}9.9) \times 10^{-6}\)</span></td>
          <td><button class="table-mean" type="button">1.7</button><span class="table-range">1.3–2.4</span></td>
        </tr>
        <tr>
          <th scope="row">Accuracy-matched RK4</th>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td><button class="table-mean" type="button">\(3.9 \times 10^{-6}\)</button><span class="table-range">\((2.0\text{–}6.6) \times 10^{-6}\)</span></td>
          <td><button class="table-mean" type="button">0.93</button><span class="table-range">0.88–0.96</span></td>
        </tr>
        <tr>
          <th scope="row">Original program</th>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>0</td>
          <td>12</td>
        </tr>
      </tbody>
    </table>
  </div>
<figcaption id="small-model-fastest-ciq-comparison-caption">Cells show means. For layer width, we average the number of neurons across each network’s hidden layers, then average across networks. Hover over, tap, or focus an underlined value to see its minimum and maximum.</figcaption>
</figure>

In both the number of parameters and the inference latency, there's a clear downward trend as we progress through versions of Astra.
<!-- The most striking metric here is the number of hidden layers these constructions use.
GPT-6.3 Astra achieves the lowest median inference latency, but it uses 69 layers on average. -->
We said our goal wasn't to achieve speedups over the original program, but the networks Astra constructed are $$\mathord{\approx} 1.8\times$$ slower than the accuracy-matched program, so it's still natural to ask...

<!-- GPT-6.2 used one hidden layer in all 15 trials. GPT-6.3 used one in 13 trials. Its other two networks had 51 and 75 hidden layers, which brings the mean up to 9.3. -->

<!-- {% include post-todo.html text="Rewrite the comparison with RK4 and the transition to the next section. GPT-6.3 averaged 1.66 µs, the 14-step solver 0.93 µs, and the original program 12.43 µs." %} -->

<!-- <figure class="post-figure" id="small-model-ciq-ranges">
  <div class="post-table" markdown="0">
    <table aria-labelledby="small-model-ciq-ranges-caption">
      <thead>
        <tr>
          <th scope="col">Construction Method</th>
          <th scope="col">Hidden Layers</th>
          <th scope="col">Allocated Parameters</th>
          <th scope="col">Test MSE</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th scope="row">GPT-6.2 Astra</th>
          <td>19–73</td>
          <td>1,290–11,185</td>
          <td>\(3.24 \times 10^{-6}\) to \(9.52 \times 10^{-6}\)</td>
        </tr>
      </tbody>
    </table>
  </div>
  <figcaption id="small-model-ciq-ranges-caption">Each column shows the minimum and maximum across all 15 final networks, pooling three independent trials at each of five values of \(\mu\).</figcaption>
</figure>

<figure class="post-figure" id="small-model-test-mse">
  <div class="post-table" markdown="0">
    <table aria-labelledby="small-model-test-mse-caption">
      <thead>
        <tr>
          <th scope="col">Construction Method</th>
          <th scope="col">Test MSE (Mean ± SD)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th scope="row">Random Initialization</th>
          <td>\(1.7 \pm 0.061\)</td>
        </tr>
        <tr>
          <th scope="row">Astra</th>
          <td>\((5.0 \pm 7.6) \times 10^{-7}\)</td>
        </tr>
      </tbody>
    </table>
  </div>
</figure> -->

<!-- And it turns out that Astra can construct a network that achieves very low loss on average. -->
<!-- : $$\mathord{\approx} 5 \times 10^{-7}$$! -->
<!-- For comparison, random initialization achieves a loss of $$\mathord{\approx}1.7$$. -->
<!-- But if we look at statistics for the construction Astra used, it uses an alarming number of layers. -->

<!-- <figure class="post-figure" id="small-model-architecture">
  <div class="post-table architecture-table" markdown="0">
    <table aria-labelledby="small-model-architecture-caption">
      <thead>
        <tr>
          <td></td>
          <th scope="col">Mean Width</th>
          <th scope="col">Maximum Width</th>
          <th scope="col">Network Depth</th>
          <th scope="col">Allocated Parameters</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th scope="row">Astra</th>
          <td>39 <span class="table-sd">± 3</span></td>
          <td>210 <span class="table-sd">± 140</span></td>
          <td>280 <span class="table-sd">± 48</span></td>
          <td>84k <span class="table-sd">± 1.4k</span></td>
        </tr>
      </tbody>
    </table>
  </div>
</figure> -->

## What About Standard Training?

A point of comparison to agentic compilation is gradient-based training.
Before observing the architectures Astra produced, we swept over 24 MLP architectures with the number of hidden layers varying over $$\{1, 2, 3, 4\}$$ and the hidden width varying over $$\{8, 16, 32, 64, 128, 256\}$$.
We selected the fastest MLP in this grid that achieves $$\leq 10^{-5}$$ test MSE through gradient-based training, and we arrived at an architecture that had 3 hidden layers of width 64 (more details in [Appendix B](#appendix-b)).

<figure class="post-figure" id="small-model-trained-mlp">
  <div class="post-table" markdown="0">
    <table aria-labelledby="small-model-trained-mlp-caption">
      <thead>
        <tr>
          <th scope="col">Model</th>
          <th scope="col">Hidden Layers</th>
          <th scope="col">Allocated Parameters</th>
          <th scope="col">Test MSE</th>
          <th scope="col">Inference Latency (µs)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th scope="row">Trained MLPs</th>
          <td>3</td>
          <td>8.6k</td>
          <td><button class="table-mean" type="button">\(4.7 \times 10^{-6}\)</button><span class="table-range">\((3.0\text{–}7.2) \times 10^{-6}\)</span></td>
          <td><button class="table-mean" type="button">2.3</button><span class="table-range">2.2–2.4</span></td>
        </tr>
      </tbody>
    </table>
  </div>
<!-- <figcaption id="small-model-trained-mlp-caption">Means and ranges across 15 trained networks, with three seeds at each of five values of \(\mu\). We timed them in the same batch as the Astra networks and both solvers.</figcaption> -->
</figure>

So in this setting, gradient-based training produces slower networks than the best networks produced by agentic compilation ($$2.3 \mu$$s vs. $$1.7\mu$$s).
In the architecture search above though, there's a network very similar to the architecture Astra found; it has one hidden layer and a hidden width of 256.
We didn't choose it because it didn't meet the accuracy target when we used standard training, but we used a fixed learning rate in the architecture search above.
What if we target the architecture Astra produced but sweep over learning rates?
When we did this, gradient-based training achieved lower loss than the Astra construction on the same architecture.
Moreover, we can even use the weights Astra constructs as an initialization that we then finetune with gradient-based training!

TODOO INSERT TABLE SHOWING ALL OF THE CONDITIONS DESCRIBED ABOVE
TODOO INSERT TABLE SHOWING ALL OF THE CONDITIONS DESCRIBED ABOVE
TODOO INSERT TABLE SHOWING ALL OF THE CONDITIONS DESCRIBED ABOVE
TODOO INSERT TABLE SHOWING ALL OF THE CONDITIONS DESCRIBED ABOVE
TODOO INSERT TABLE SHOWING ALL OF THE CONDITIONS DESCRIBED ABOVE
TODOO INSERT TABLE SHOWING ALL OF THE CONDITIONS DESCRIBED ABOVE
TODOO INSERT TABLE SHOWING ALL OF THE CONDITIONS DESCRIBED ABOVE
TODOO INSERT TABLE SHOWING ALL OF THE CONDITIONS DESCRIBED ABOVE

{% include post-todo.html text="Make sure there's an appendix with all of the methodological details." %}




TODO USE THIS PARAGRAPH ONCE WE HAVE THE RESULTS WHERE WE USE STANDARD TRAINING ON THE ARCHITECTURE THAT ASTRA PRODUCED
A practical takeaway from these results is that, even if standard training produces more efficient networks than Astra, architecture search can be significantly more expensive than Astra.
Astra can potentially serve to provide an upper bound on the architecture size you need to search.

Out of curiosity, we can still ask: what happens if we tell Astra to target the architecture above?
So we asked it to minimize MSE using exactly three hidden layers of width 64.

<figure class="post-figure" id="small-model-fixed-ciq-comparison">
  <div class="post-table" markdown="0">
    <table aria-labelledby="small-model-fixed-ciq-comparison-caption">
      <thead>
        <tr>
          <th scope="col">Model</th>
          <th scope="col">Test MSE</th>
          <th scope="col">Trials with Test MSE \(\leq 10^{-5}\)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th scope="row">GPT-6 Astra</th>
          <td><button class="table-mean" type="button">\(2.0 \times 10^{-3}\)</button><span class="table-range">\(4.7 \times 10^{-4}\text{–}5.1 \times 10^{-3}\)</span></td>
          <td>0/15</td>
        </tr>
        <tr>
          <th scope="row">GPT-6.2 Astra</th>
          <td><button class="table-mean" type="button">\(3.7 \times 10^{-5}\)</button><span class="table-range">\(1.8 \times 10^{-6}\text{–}2.6 \times 10^{-4}\)</span></td>
          <td>6/15</td>
        </tr>
        <tr>
          <th scope="row">GPT-6.3 Astra</th>
          <td><button class="table-mean" type="button">\(9.2 \times 10^{-6}\)</button><span class="table-range">\(4.8 \times 10^{-7}\text{–}3.0 \times 10^{-5}\)</span></td>
          <td>11/15</td>
        </tr>
      </tbody>
    </table>
  </div>
<figcaption id="small-model-fixed-ciq-comparison-caption">Test MSE is the mean across 15 fixed-architecture networks per version. Hover over, tap, or focus a mean to see its range. The last column counts individual networks that met the test threshold.</figcaption>
</figure>

Again, we see a clear improvement in capabilities with each minor version of GPT-6.
GPT-6 Astra is unable to target this architecture in any trials, but GPT-6.2 and 6.3 Astra achieve increasingly higher success rates.

{% include post-todo.html text="AdamW can target the architecture 6.3 found and achieve lower loss. It can match the loss using a network with width 130 actually. Need to update this section in light of this finding. A potential usage of 6.3 is to narrow down the architecture search space." %}

## Cost Comparison {#cost-comparison}

If we think about how we would decide whether to use gradient-based training or agentic compilation, what we really care about is the Pareto frontier of cost vs. inference latency.
In the plot below, we consider the conditions where Astra chooses its own architecture (the **Free** condition) and where we force Astra to use the architecture chosen by architecture search (the **Fixed** condition).

<!-- For these two plots, we include only networks that achieved test MSE $$\leq 10^{-5}$$. That leaves 44 Free networks, 17 Fixed networks, and all 15 trained networks. GPT-6 Fixed has no passing trials. Hover over a marker or select its label to see the individual trials. -->

<link rel="stylesheet" href="{{ '/assets/weight-space-programming/surrogate-compilation/construction-latency.css' | relative_url }}">
<figure class="post-figure" id="small-model-construction-inference-latency" aria-label="Construction time versus inference latency" data-construction-latency data-source="{{ '/assets/weight-space-programming/surrogate-compilation/small-model-construction-inference-latency.json' | relative_url }}">
  <div class="frontier-header">
    <span>Inference Latency (µs)</span>
    <label class="frontier-search">
      <input type="checkbox" name="training-search" checked>
      Include architecture search cost
    </label>
  </div>
  <div class="frontier-plot" role="group" aria-label="Construction time versus inference latency. Lower and farther left is better."></div>
  <output class="frontier-detail" aria-live="polite">Hover over, focus, or tap a label to see individual passing trials.</output>
  <figcaption id="small-model-construction-inference-latency-caption">
    <details class="frontier-methodology">
      <summary>Figure Methodology</summary>
      <p>Each large point shows a method’s mean construction time and mean inference latency. We pool trials across values of \(\mu\). We omit methods with no passing trials.</p>
      <p>For Astra, we measure elapsed time from the start of construction through submission, including tool calls and validation. For standard training, we assign each network the full duration of the run that trained all five networks together.</p>
      <p>With the architecture search box checked, we assume all architecture search runs are in parallel. We use the longest run’s duration as the total time for standard training because the search produces the trained networks. For fixed Astra, we add that duration to the time to generate weights. The checkbox has no effect on free Astra, which chooses its own architecture.</p>
      <p>For each network, we take the median latency of 600 warm, single-threaded C calls on an Apple M4 Max, with one input per call. The latency axis is logarithmic.</p>
      <p>The green line connects the methods on the Pareto frontier.</p>
    </details>
  </figcaption>
</figure>
<script type="module" src="{{ '/assets/weight-space-programming/surrogate-compilation/construction-latency.js' | relative_url }}"></script>

Standard training is Pareto-optimal but not by much.
We assume the architecture search is run in parallel, which uses a lot of GPUs, so it's possible that the comparison reverses if we consider dollar cost instead of construction time.
To make this comparison, we use API prices for the Astra token usage and the cost of renting GPUs to train the networks.

<!-- With all 72 search runs in parallel, standard training would take 45 seconds. With the architecture given, it took 25 seconds on average. Across passing Free trials, construction took 76 seconds for GPT-6, 54 seconds for GPT-6.2, and 76 seconds for GPT-6.3 on average. Standard training therefore took about 18–41% less time with parallel search included, or 55–67% less with the architecture given. -->

<figure class="post-figure" id="small-model-construction-cost-inference-latency" aria-label="Estimated construction cost in US dollars versus inference latency" data-construction-latency data-metric="usd" data-source="{{ '/assets/weight-space-programming/surrogate-compilation/small-model-construction-inference-latency.json' | relative_url }}">
  <div class="frontier-header">
    <span>Inference Latency (µs)</span>
    <label class="frontier-search">
      <input type="checkbox" name="dollar-search" checked>
      Include architecture search cost
    </label>
  </div>
  <div class="frontier-plot" role="group" aria-label="Estimated construction cost in US dollars versus inference latency. Lower and farther left is better."></div>
  <output class="frontier-detail" aria-live="polite">Hover over or tap a label to see individual passing trials.</output>
  <figcaption id="small-model-construction-cost-inference-latency-caption">
    <details class="frontier-methodology">
      <summary>Figure Methodology</summary>
      <p>Each large point shows a method’s mean estimated construction cost and mean inference latency. We pool trials across values of \(\mu\), giving equal weight to each network with test MSE \(\leq 10^{-5}\). We omit methods with no passing trials.</p>
      <p>For standard training, we multiply the recorded GPU-hours by the <a href="https://www.runpod.io/gpu-models/l40s">L40S rental rate</a> of $1.09 per GPU-hour. Each training run fits five networks together. We assign each network the full cost of the run.</p>
      <p>For each Astra attempt, we apply Standard API rates to the recorded token counts. Per million uncached input, cached input, and output tokens, respectively, we use $10, $1, and $50 for <a href="https://developers.openai.com/api/docs/models/gpt-6-astra">GPT-6</a> and $8, $0.40, and $40 for <a href="https://developers.openai.com/api/docs/models/gpt-6.2-astra">GPT-6.2</a> and <a href="https://developers.openai.com/api/docs/models/gpt-6.3-astra">GPT-6.3</a>. Output counts include reasoning tokens. We exclude local tool execution and evaluation.</p>
      <p>With the box checked, we sum GPU-hours across all 72 architecture search runs. This total includes training the selected networks, so we count it once for standard training. For fixed Astra, we add the search cost to the cost of generating weights. The checkbox has no effect on free Astra, which chooses its own architecture.</p>
      <p>For each network, we take the median latency of 600 warm, single-threaded C calls on an Apple M4 Max, with one input per call. The latency axis is logarithmic.</p>
      <p>The green line connects the methods on the Pareto frontier. A method lies on the frontier if no other method improves on either cost or latency without increasing the other.</p>
    </details>
  </figcaption>
</figure>

{% include post-todo.html text="Be consistent about 'standard training' or 'gradient-based training'" %}

In terms of dollar costs, gradient-based training isn't even Pareto-optimal, unless we exclude the cost of architecture search.
One possibility for the future of agentic compilation is for agents to choose the initial architecture for training, then we use standard training (or [agent-augmented training](https://x.com/SimulatedAnneal/status/2112936831398375800)) to train it.
That's an experiment for another blog post.

<!-- ## Graveyard
### Task Variants

The prompt “generate a neural network that acts as a solution of this ODE” has a lot of degrees of freedom, so to better understand where Astra succeeds and fails, we consider two concretizations of the task:

1. **Astra Fixed.** Given just the problem description, generate weights for the network, using the architecture we selected above.
2. **Astra Free.** Given just the problem description, generate weights for the network, allowing Astra to choose the architecture it targets, with the constraint that it must have at most 10 times as many parameters as our selected architecture.

The methodology is in [Appendix C](#appendix-c) and the prompts we used for each variant are in [Appendix D](#appendix-d).


### Results

Astra achieved a mean test error below the target of 1e-5 when it was allowed to choose its own architecture.  But when Astra was given an architecture to target, it generally achieved no lower than 1e-3 test error.

This result raises a question: how do the architectures chosen by Astra differ from the ones we selected for trained networks?


The most striking difference is the number of layers.
Whereas our selected architecture uses 4 layers, the Astra-generated architecture uses 284 on average!  It uses smaller hidden widths, but it still allocates almost 10 times as many parameters.

Unsurprisingly, choosing an architecture with $$71\times$$ as many layers as a trained neural network incurs some severe wall-clock performance penalties.
In fairness though, we didn’t tell Astra it would be evaluated on wall-clock performance, so it’s possible that it might have chosen a better architecture here if we had.
See [Appendix F](#appendix-f) for the timing methodology.

<figure class="post-figure" id="small-model-latency">
  <div class="post-table latency-table" markdown="0">
    <table aria-labelledby="small-model-latency-caption">
      <thead>
        <tr>
          <td></td>
          <th scope="col">CPU (\(\mu\mathrm{s}\))</th>
          <th scope="col">GPU (\(\mu\mathrm{s}\))</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th scope="row">Our Selected Architecture</th>
          <td>35 <span class="table-sd">± 0.1</span></td>
          <td>150 <span class="table-sd">± 0.6</span></td>
        </tr>
        <tr>
          <th scope="row">Astra Free</th>
          <td>1,400 <span class="table-sd">± 230</span></td>
          <td>5,400 <span class="table-sd">± 1,100</span></td>
        </tr>
      </tbody>
    </table>
  </div>
  <figcaption id="small-model-latency-caption">PyTorch single-input latency. Values show the mean across five ODE instances. The ± values are sample standard deviations.</figcaption>
</figure>


We’ve looked at characteristics of the models produced by standard training and Astra, but there’s also a question of the cost of constructing these networks, in both time and money.



So standard training takes about 25 seconds, and Astra takes about 1–12 minutes.
It's interesting that the fixed-architecture constraint significantly increased the amount of time Astra required to generate weights.
If we use API prices for the Astra token usage and the cost of renting L40S GPUs to train the networks, we can compare both methods in terms of dollar costs.

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/small-model-construction-cost.webp' | relative_url }}" alt="Estimated model construction cost" width="1318" height="781" loading="lazy" decoding="async">
</figure>

So standard training is much cheaper than generating networks with Astra (about \$0.0075 vs. \$0.34–2.15).  It seems likely to me that the economics vary quite a bit depending on the task though (e.g., reinforcement learning is much more expensive than supervised learning and maybe Astra is more competitive there).
We also have some evidence that when we move to larger models, the economics become more favorable for agent-generated weights (see [Appendix G](#larger-models)). -->


## Analysis of Astra's Fastest Construction {#analysis-new-draft}

<!-- We've shown high-level statistics for the constructions Astra produced (e.g., the number of hidden layers and the number of parameters), but to understand the capabilities of Astra, it's more instructive to dissect these constructions.

First, we'll cover the condition where Astra chooses its own architecture, then we'll look at the condition where we force it to target an architecture.
We ran multiple trials for each condition, so the constructions Astra produced sometimes differed.
We select and analyze representative constructions.

{% include post-todo.html text="Less robotic intro" %}

### When Astra Chooses the Architecture {#analysis-new-free} -->
The function we want our neural surrogate to approximate is the endpoint map. For this ODE, the endpoint map $$f: [-2,2]^2 \to \mathbb{R}^2$$ takes an initial condition $$(x_0,v_0)$$ and returns the oscillator's state $$f(x_0,v_0)=(x_5,v_5)$$ five time units later.
We looked through the programs Astra wrote to generate its weights and identified four distinct approaches to constructing these networks.

<!-- {% include post-todo.html text="Note somewhere that Astra has an affinity for approximating one-dimensional functions instead of multivariate functions" %} -->

<figure class="post-figure" id="analysis-new-free-methods" markdown="1">
<div class="post-table" markdown="1">

| Construction Method | GPT-6 | GPT-6.2 | GPT-6.3 |
|:---|---:|---:|---:|
| Triangular-grid interpolation | 9 | 0 | 0 |
| Polynomial ridge decomposition | 1 | 15 | 5 |
| Fourier/Radon ridge decomposition | 1 | 0 | 8 |
| Time stepping at inference | 4 | 0 | 2 |
| **Total** | **15** | **15** | **15** |

</div>
</figure>

In 39 of 45 trials, Astra constructed a network that approximates the endpoint map directly.
The other six networks implement an ODE solver in their weights, advancing the oscillator through time during inference.
[Appendix H](#appendix-h) walks through an example of the latter approach.
What's particularly interesting is how often Astra found a way to reduce the problem of approximating a function of two variables to approximating a collection of functions of one variable.
Both ridge decomposition methods exploit this idea, and together they account for 30 of the 45 constructions.
The two methods differ in how Astra obtains those one-dimensional functions.
One uses expansions in orthogonal polynomials, while the other uses the Radon transform. We'll walk through the latter, since it produced one of the fastest networks in the results table, with just one hidden layer.

#### Radon Ridge Decomposition

The core idea behind GPT-6.3 Astra's construction is the same idea that enables CT scans: the [Radon transform](https://en.wikipedia.org/wiki/Radon_transform).
In a CT scan, one recovers a 3D image from many 2D x-rays taken at different angles.
Similarly, Astra decomposes the task of approximating the endpoint map---which varies in both $$x$$ and $$v$$---into the task of approximating many one-dimensional projections of the endpoint map.
Now, why would it do this?
Why not use a more direct approximation of the 2D function?

**An Uninspired Approach.**
That's what GPT-6 did, and it corresponds to the "triangular-grid interpolation" construction method in the table above.
In this approach, Astra first approximates the endpoint map offline by dividing the input region $$[-2, 2]^2$$ into a grid of evenly spaced points, then for each grid point, it simulates the ODE forward to obtain the final state.
Now, say you want to know the final state for an initial condition $$(x, v)$$ that is between grid points.
First, you split each square in the grid along a diagonal, so you now have triangles.
Whichever triangle $$(x,v)$$ lands in, you interpolate the output values at its three vertices using the barycentric coordinates of $$(x,v)$$.
One way of conceptualizing this interpolation operation is to first suppose that each vertex has an associated [hat function](https://cseweb.ucsd.edu/~alchern/teaching/cse270_wi24/5-1FiniteElementExteriorCalculus.pdf#page=5), which evaluates to one at that vertex's coordinates and falls linearly to zero at its neighbors.
If we just evaluate those hat functions at $$(x,v)$$ and sum up the results, then it's equivalent to interpolating with barycentric coordinates.
To implement this approach in weights, Astra uses two hidden layers to evaluate these hat functions, then the final layer computes the weighted sum of the endpoint map's values, to give the interpolated output value.

**Aligning With The Natural Computation Structure.**
This approach works, but there are a few problems: (1) creating a hat function for each grid point uses a lot of neurons, which increases network width, and (2) evaluating these hat functions seems to require two hidden layers; we want a single hidden layer.
GPT-6.2 and 6.3 Astra achieved this goal by working backwards from the computation structure of a ReLU MLP.
For simplicity, suppose we're only computing the final position of the oscillator and ignoring the velocity.
Look at the computation that a ReLU MLP with a single hidden layer performs to compute the final position:

$$
\hat{x}_5 = b + \sum_{i=1}^n c_i \operatorname{ReLU}(a_i x + b_i v + d_i),
$$

where $$n$$ is the number of neurons in the hidden layer.
We can view the expression $$a_i x + b_i v$$ as being a projection $$s = a_i x + b_i v$$ onto a single dimension.
So each hidden neuron is computing a projection, followed by a one-dimensional function $$\operatorname{ReLU}(s + d_i)$$.

Now suppose three neurons have identical incoming weights, so they all compute the projection $$s = ax + bv$$, but they have different biases and outgoing weights.
Together, they compute

$$
g_i(s) = c_1\operatorname{ReLU}(s+d_1) + c_2\operatorname{ReLU}(s+d_2) + c_3\operatorname{ReLU}(s+d_3).
$$

This is just a one-dimensional piecewise-linear function with three breakpoints.
The bias $$d_i$$ for each neuron determines where each breakpoint is placed and, in the regions where neuron $$i$$ is active, its outgoing weight $$c_i$$ contributes to the slope in that region.

{% include projection-and-spline.html %}

{% include post-todo.html text="Make sure $$s$$ and $$q$$ notation is consistent with figure above and notation below." %}

Now imagine we have several groups of neurons, each group sharing a different projection $$s_i = a_i x + b_i v$$.
Our network computes something like

$$
\hat x_5 = g_1(s_1)+g_2(s_2)+g_3(s_3)+g_4(s_4)+\cdots.
$$

So Astra reasoned that if it can mathematically decompose the endpoint map into a sum of one-dimensional functions along different projections, then it immediately knows how to express that decomposition as a neural network.
And because every neuron operates directly on the original input, the entire construction fits into one hidden layer.

**The Radon Transform.**
Now let's take a closer look at the Radon transform to see why it fits so cleanly into this computation structure.
The Radon transform consists of first computing many one-dimensional projections of the original function.
To compute a projection $$P_\theta$$, we choose an angle $$\theta \in [0, \pi)$$ that determines two perpendicular unit vectors

$$
  u_\theta = \begin{pmatrix}
    \cos \theta \\
    \sin \theta
  \end{pmatrix},
  \qquad
  u_\theta^\perp = \begin{pmatrix}
    -\sin \theta \\
    \cos \theta
  \end{pmatrix}.
$$

Then, for every $$s \in \mathbb{R}$$, the value of $$P_\theta$$ at $$s$$ is given by the line integral

$$
P_\theta(s) = \int_{-\infty}^\infty f(s u_\theta + qu_\theta^\perp) dq.
$$

<!-- The collection of line integrals over all $$\theta$$ is the Radon transform of $$f$$. -->
The collection of projections $$P_\theta$$ over all $$\theta \in [0,\pi)$$ is the Radon transform of $$f$$.
Each $$P_\theta(s)$$ is a one-dimensional function.
To use these line integrals to reconstruct $$f$$, we first lift each $$P_\theta(s)$$ to a two-dimensional *ridge function* $$R_\theta(x, y)$$, where we assign the same value to every input whose projection onto $$u_\theta$$ is $$s$$:
<!-- every input perpendicular to the line $$s$$ that we projected onto: -->

$$
R_\theta(x, y) = P_\theta\left(u_\theta^\top \begin{pmatrix} x \\ y \end{pmatrix} \right).
$$

{% include line-integral.html %}

To develop some intuition for how we might reconstruct the original function from these projections, suppose that our original function consists of a single narrow peak, and that we don't know where that peak is located.

Suppose we first compute the projection at $$\theta=0$$, corresponding to vertical line integrals. By looking at where the resulting one-dimensional function peaks, we can infer the $$x$$ coordinate of the original peak.
However, we've lost all information about its $$y$$ coordinate.
Similarly, if we compute the projection at $$\theta=\pi/2$$, we can infer the $$y$$ coordinate of the peak, but we've lost all information about its $$x$$ coordinate.
Together, these two projections tell us exactly where the peak is!

So one way to identify the location of the original peak is to add the two ridge functions together and see where the resulting function is largest.
What happens if we introduce more projection angles?
Each additional ridge function produces another stripe passing through the original peak.
At the location of the peak, all of these stripes reinforce one another.
Everywhere else, only a fraction of them do.

{% include locating-a-peak.html %}

This suggests a strategy for approximately reconstructing the original function.
Take projections at many different angles, lift them into ridge functions, and sum them together.
This operation is called *backprojection*:

$$
\tilde f(x,y)=\frac{1}{2\pi}\int_0^\pi R_\theta(x,y)\,d\theta.
$$

In practice, we can't take infinitely many x-rays, and we can't use infinitely many neurons to produce all ridge functions, so we approximate this integral.
Astra chose to use 13 different angles $$\theta_j = \frac{j\pi}{13}$$ for $$j = 0, \ldots, 12$$, yielding the Riemann sum

$$
\begin{align*}
f(x,y) & \approx \frac{1}{2\pi}\sum_{j=0}^{12} R_{\theta_j}(x, y) \frac{\pi}{13} \\
       & = \frac{1}{26}\sum_{j=0}^{12} R_{\theta_j}(x, y).
\end{align*}
$$

**Ramp Filtering.**
There's just one problem.
If we look again at the case above where there is a single narrow peak, although we've correctly identified the location of the original peak, we've also assigned positive values to points surrounding it.
Each stripe in a ridge function contributes brightness along its entire length, and those contributions don't disappear simply because we add more ridge functions with stripes at different angles.
As a result, we recover a blurry version of the original function.

How do we fix this?
What we'd like is for each ridge function to make a large positive contribution wherever a peak actually exists, while also making negative contributions that cancel out the blur introduced by the other ridge functions.
It turns out there's a mathematical operation we can apply to each one-dimensional projection independently that accomplishes exactly this.
It's called the *ramp filter*.

The effect of the ramp filter is to sharpen the peaks in our projections and introduce negative values around them, producing filtered projections $$g_\theta$$ from each original projection $$P_\theta$$.
When we backproject these filtered projections, the negative contributions will cancel the unwanted positive contributions that previously caused the blur.
Mathematically, we express the ramp filter as an integral that compares the current point to all other points, weighted by their proximity to the current point:

$$
g_\theta(s)=
\frac{1}{\pi}
\int_0^\infty
\frac{
2P_\theta(s)-P_\theta(s+t)-P_\theta(s-t)
}{t^2}\,dt.
$$

The $$\frac{1}{\pi}$$ factor is a normalization constant that ensures the reconstructed function has the correct scale.
The corresponding filtered ridge functions $$R_\theta^{\text{filtered}}(x, y)$$ are defined as

$$
R_\theta^{\text{filtered}}(x, y) = g_\theta\left(u_\theta^\top\begin{pmatrix}x \\ y \end{pmatrix}\right).
$$

{% include post-todo.html text="We should be consistent about whether we're using (x,v) or (x,y) as arguments and if we use the latter, make $$f$$ a distinct symbol from the $$f$$ we're using for the van der pol oscillator endpoint map. Also consider how the conceptual notation aligns with the notation we use to describe the MLP implementation." %}

{% include ramp-filter-integral.html %}

Remarkably, the cancellation introduced by ramp filtering is exact in the continuous case.
We can therefore reconstruct our original function using

$$
f(x,y)=\frac{1}{2\pi}\int_0^\pi
R_\theta^{\text{filtered}}(x, y)\,d\theta.
$$

This procedure is called *filtered backprojection*.
In practice, we can't take infinitely many x-rays, and we can't use infinitely many neurons to produce all of these ridge functions, so Astra chose 13 equally spaced angles $$\theta_j = j\pi/13$$ for $$j=0,\ldots,12$$, yielding the Riemann sum

$$
\begin{aligned}
f(x,y)
&\approx \frac{1}{2\pi}\sum_{j=0}^{12}
R_\theta^{\text{filtered}}(x, y)
\frac{\pi}{13}\\
&=\frac{1}{26}\sum_{j=0}^{12}
R_\theta^{\text{filtered}}(x, y).
\end{aligned}
$$

{% include ramp-filtering.html %}

And now we're back to precisely the computational structure we wanted!
All that remains is to approximate each of these 13 one-dimensional functions with a piecewise-linear function and translate those into ReLU weights.

<!-- #### From Filtered Projections to Neural Network Weights -->

**Smoothing The Line Integral Domain.**
Let's return to our original problem of approximating the endpoint map of the Van der Pol oscillator.
First, there's a small practical detail we need to address.
Our definition of the Radon transform involves taking line integrals over an infinite domain.
How are we supposed to do that?

One solution is to simply define the endpoint map to be zero everywhere outside the square $$[-2,2]^2$$.
Unfortunately, this introduces discontinuities along the boundary of the square. Recall that the ramp filter compares neighboring values and weights their differences by the inverse square of their distance. At a discontinuity, two arbitrarily close points can have substantially different values, causing the filtered projection to grow arbitrarily large near the discontinuity. Since we ultimately want to approximate these filtered projections with as few piecewise-linear segments as possible, we'd like to avoid introducing such features.

Instead, Astra extends the endpoint map beyond the square and smoothly tapers it to zero.
Specifically, it multiplies the endpoint map by a radially symmetric function that is one within a radius of $$2.85$$ and falls smoothly to zero at a radius of $$4$$.
Since the corners of our square lie at a distance of $$2\sqrt{2}\approx2.83$$ from the origin, this modification leaves the endpoint map unchanged throughout the region we care about.

Astra then numerically computes the line integrals and applies the ramp filter for each of its 13 chosen angles.
At this point, Astra has 13 one-dimensional functions, each represented by a collection of sampled values.

<!-- **Where should we put the neurons?** -->
<!-- **Piecewise-Linear Approximation With Neurons.** -->
<!-- A single ReLU neuron implements a piecewise-linear function with two linear segments; we can change the slope of that function by changing its outgoing weight, and we can change the point where the function activates by changing the neuron's bias.
By adding the results of many ReLU neurons, one can implement piecewise-linear functions with an arbitrary number of segments.
So we can approximate these 13 one-dimensional functions using collections of neurons that implement piecewise-linear functions.

{% include relu-neurons.html %}

Try changing the outgoing weight of neuron 1 in the visualization above. Notice that this changes the slope of both segments to the right of its breakpoint. Now try changing the outgoing weight of neuron 2. This changes the slope of only the last segment.
Why the difference? Once a ReLU neuron becomes active, it continues contributing to the slope of every subsequent segment. The slope of any particular segment is therefore the sum of the outgoing weights of all neurons active on that segment. -->

**Piecewise-Linear Approximation With Neurons.**
Earlier, we saw how a collection of ReLU neurons can implement a piecewise-linear function. Astra now faces the inverse problem. Given a piecewise-linear approximation of each of its 13 one-dimensional functions, how should it set the weights of the neurons?
Recall the example from our [earlier visualization](#projection-and-spline). With the default weights, the successive slopes of the function were 0, 2, −1, and 0. How did we arrive at outgoing weights of 2, −3, and 1?
Once a ReLU neuron becomes active, it continues contributing to the slope of every subsequent segment. So each neuron's outgoing weight must equal the change in slope at its breakpoint. To go from a slope of 2 to a slope of −1, for example, the second neuron must contribute a slope of −3.

More generally, suppose our piecewise-linear approximation has breakpoints $$r_1,\ldots,r_n$$ and successive slopes $$m_0,\ldots,m_n$$.
We can express it exactly as

$$
\hat g_\theta(s)
=
b+m_0s+
\sum_{i=1}^n
(m_i-m_{i-1})\operatorname{ReLU}(s-r_i).
$$

Here, $$b$$ and $$m_0$$ are the intercept and slope of the first linear segment. We'll come back to how Astra implements this initial linear segment shortly.
<!-- where we implement the initial slope $$m_0s$$ using the identity $$s = \operatorname{ReLU}(s) - \operatorname{ReLU}(-s)$$. -->
Substituting $$s=x\cos\theta+v\sin\theta$$, we obtain a recipe for constructing each hidden neuron in the piecewise-linear approximation of the ramp-filtered line integral for angle $$\theta_j$$, where $$j \in \{0, \ldots, 12\}$$.

<div class="post-table" markdown="1">

| Parameter | Value |
|---|---|
| Incoming weight from $$x$$ | $$\cos\theta$$ |
| Incoming weight from $$v$$ | $$\sin\theta$$ |
| Bias | $$-r_i$$ |
| Outgoing weight | $$m_i-m_{i-1}$$ |

</div>

Here we've absorbed the factor of $$1/26$$ from our reconstruction formula into the piecewise-linear functions.

**Efficient Piecewise-Linear Approximation.**
But how do we allocate neurons towards this piecewise-linear approximation?
The simplest approach would be to choose a collection of evenly spaced points along the function and connect adjacent points with straight lines.
But recall that we're trying to construct the fastest possible network.
Every additional breakpoint in our piecewise-linear approximation costs us another neuron.
Can we be more judicious about where we place them?

Astra makes two observations:

- In regions where the function is nearly linear, we can get away with relatively few breakpoints. In regions where the function bends sharply, we need more.
- Some values of $$s$$ occur more frequently than others when we sample inputs uniformly from our original square. We should allocate more breakpoints to regions that we're more likely to visit.

Combining these two observations, Astra derives the following expression for the density of breakpoints along each filtered projection:

$$
\rho_\theta(s)\propto
\left(
p_\theta(s)|g_\theta''(s)|^2
\right)^{1/5},
$$

where $$p_\theta(s)$$ is the probability density of the projected input $$s$$, and $$g_\theta''(s)$$ measures how rapidly the slope of the filtered projection is changing.

{% include astra-breakpoint-placement.html %}

But what about those initial linear terms we put aside earlier?
Recall that $$s=x\cos\theta+v\sin\theta$$, so each initial linear term $$m_0s$$ is itself a linear function of $$x$$ and $$v$$.
Adding together the initial linear terms from all 13 directions, we obtain a single linear function of the form

$$
Ax+Bv.
$$

How many ReLU neurons do we need to implement this function?
Since $$x,v\in[-2,2]$$, we can exploit the identities

$$
\operatorname{ReLU}(x+2)=x+2,\qquad
\operatorname{ReLU}(v+2)=v+2.
$$

So Astra implements all 13 initial linear terms using just two additional neurons, absorbing the unwanted constant $$2A+2B$$ into the output bias.

What about final velocity? So far, we've been considering only the problem of approximating final position. But recall that we also want our network to predict final velocity. Can we reuse the same neurons for both?
We can! Each hidden neuron introduces a breakpoint whose location is determined entirely by its incoming weights and bias. By giving each neuron two outgoing weights, we can independently specify how much the slope of each function changes at that breakpoint.
This does mean we need to consider both functions when deciding where to place our breakpoints. Astra accomplishes this by replacing the squared second derivative in the expression above with the sum of the squared second derivatives of the two functions:

$$
|g_{\theta,x}''(s)|^2+|g_{\theta,v}''(s)|^2.
$$

Astra makes one further refinement to improve the error of the piecewise-linear approximation.
Naively, for each chosen breakpoint, it seems we would want to exactly match the target function's value at that point.
But, for example, if you connect two points on a convex curve with a straight line, the line consistently overestimates the function between those points.
The opposite happens on a concave curve.
To compensate for this effect, Astra slightly adjusts the function values at the breakpoints based on the local curvature before computing the slopes of the linear segments.

{% include breakpoint-shift.html %}

**Bringing It All Together.**
For each of the 13 directions, Astra chooses breakpoints, adjusts the function values at those breakpoints to account for curvature, and computes the resulting changes in slope. Each breakpoint becomes a hidden neuron, with two outgoing weights encoding the changes in slope for final position and velocity.
Across all 13 directions, this gives us 218 hidden neurons. Adding the two neurons that implement the initial linear terms brings us to 220.
The result is a neural network with **one hidden layer, 220 neurons, and 1,102 parameters** that achieves a test MSE of $$8.5\times10^{-6}$$.
At inference time, there's no numerical integration, no Radon transform, and no ramp filtering.
All of that work has already been done and encoded in the weights of the network.

<!-- **Fourier Ridge Decomposition.**
The difference between Fourier ridge decomposition and Radon ridge decomposition is SDLFJKSDKLFJDSLKFJDSKLSJFKLSDJKLFSJLKDFJ -->

<!-- Astra divided the square into a $$N \times N$$ grid of points and split each grid square along a diagonal.
To predict an endpoint inside a triangle, we can take a weighted average of the values at its three corners.

How do we tell a ReLU network which three corners to use? Give each grid point a tent-shaped function. Its height is one at that point, falls linearly to zero at the neighboring points, and stays zero outside the triangles touching the point. Inside a triangle, the three tent heights sum to one. They're exactly the interpolation weights we need.

Astra used 75 neurons in the first hidden layer to make the pieces of these tents. The second layer assembled all 361 tents. Astra simulated the oscillator at the grid points, corrected the endpoint values for the local curvature of the map, and put the resulting pairs of numbers in the output layer. This network achieved a test MSE of $$9.3\times10^{-6}$$ and took 6.15 µs per prediction. -->

<!-- #### How Can One Hidden Layer Be Enough?

GPT-6.2 used one hidden layer in all 15 trials, and GPT-6.3 did so in 13. The trick is to turn a function of two variables into a sum of functions of one variable.

Pick a direction $$u$$ and project the input $$z=(x_0,v_0)$$ onto it. The number $$s=u^\top z$$ tells us where we land along that direction. A *ridge function* $$S(u^\top z)$$ has the same value everywhere on a line perpendicular to $$u$$. By adding contributions from many directions, we can approximate both pictures at once.

$$
F(z)\approx \sum_{j=1}^{m} S_j(u_j^\top z).
$$

Each $$S_j$$ returns two numbers, one for position and one for velocity. Approximate it by a piecewise-linear curve. Suppose the slope of the position component goes from 2 to 5 at $$s=t$$. Adding $$3\operatorname{ReLU}(s-t)$$ makes exactly that change. The same neuron can change the slope of the velocity component by a different amount.

This gives us a recipe for the weights. The two incoming weights are the coordinates of $$u$$, the bias is $$-t$$, and the two outgoing weights are the changes in slope. You can try [adding two hinges](#two-relu-hinges) or [building a spline](#astra-hinge-contributions). Every hinge in every direction reads the original input, so they can all go in the same layer.

**Where do the curves come from?** Consider two trials at $$\mu=0.344$$.

GPT-6.2 drew a disk around the input square. For each of 16 directions, it simulated initial states along parallel chords of the disk and averaged the endpoints along each chord. It used these averages to compute coefficients of Chebyshev polynomials and converted the resulting curves into splines. Each direction used 24 neurons, for a total of $$16\times24=384$$.

GPT-6.3 took a different route in the fastest trial. It ran 240 RK4 steps on a grid of initial states to draw the two pictures. Then it computed their Fourier transforms along 14 directions. Inverting each filtered slice gave it a pair of curves for that direction. It put more breakpoints where those curves bent sharply and where inputs were more likely to land.

Each curve had 16 straight segments, so there were 15 interior changes of slope per direction. Two more neurons carried the linear terms. That accounts for all $$14\times15+2=212$$ hidden neurons and all $$5\times212+2=1{,}062$$ weights and biases.

Astra's first candidate in this trial had 28,802 parameters and a validation MSE of $$1.9\times10^{-9}$$. It spent the next four evaluation calls reducing the size of the network while staying below the error threshold. Construction took [68 seconds](#small-model-construction-inference-latency) in total. The final network achieved a test MSE of $$7.7\times10^{-6}$$ and took **1.25 µs** per prediction in our common timing run. The simulator ran while Astra was making the weights. Evaluating the network takes one layer of hinges and a weighted sum. -->

<!-- #### When the Network Itself Takes Time Steps

For comparison, at $$\mu=0.473$$ GPT-6 built a network that takes 14 RK4 steps every time we evaluate it. How does a ReLU network compute the $$x^2v$$ term in the differential equation? GPT-6 used the identity

$$
x^2v=\frac{(v+x)^3+(v-x)^3-2v^3}{6}
$$

and approximated each cube with the same kind of piecewise-linear curve we just saw. This time, the hinges approximate one term in the derivative. The network needs that derivative four times per RK4 step.

One hidden layer initializes the state. Each of the 56 derivative evaluations uses one layer to compute the hinges and another to combine them and update the state. That gives us $$1+14\times4\times2=113$$ hidden layers. The linear output layer reads out the final position and velocity.

### When We Fix the Architecture {#analysis-new-fixed}

We then asked Astra to fill in the weights of [the architecture we found through standard training](#small-model-trained-mlp). With three hidden layers of width 64, Astra now had to minimize MSE and received only validation MSE as feedback.

#### Encoding Reference Solutions Through Interpolation

Let's compare two constructions for $$\mu=0.430$$. GPT-6 ran the simulator at the 64 points of an $$8\times8$$ grid. It divided each grid square into two triangles and assigned one neuron to each grid point. Each of these neurons computes a little tent-shaped function that's one at its own grid point and falls linearly to zero at its neighbors.

For an input inside a triangle, the three tents at its corners tell us how much weight to give each corner. What weights should we put on the connections from those features to the two outputs? We can just copy over the 64 pairs of numbers we got from the simulator. This network achieved a test MSE of $$3.1\times10^{-3}$$.

GPT-6.2 and GPT-6.3 found ways to share neurons across many more input locations. One was to use the simulated endpoints to compute directional splines like the ones we just saw. Another was to hold position fixed and look at how each output varies with velocity. By adding a common correction to make these curves convex, Astra could use the same set of slopes for many curves, move the hinges as a function of position, and subtract the correction at the end.

#### Reusing Neurons Across Interpolation Cells

Consider GPT-6.3's most accurate network with the fixed architecture. At the same $$\mu=0.430$$, it got a test MSE of $$4.8\times10^{-7}$$. Its interpolation grid had **1,550 points**. How do you fit that into a network with only 64 neurons per layer?

GPT-6.3 first simulated the ODE on a uniform $$129\times129$$ grid to estimate where the endpoint map bends the most. It placed more knots in those regions and simulated the ODE again at 50 positions and 31 velocities. Think of the resulting table as 31 rows. Each row is a pair of splines that take an initial position and return the final position and velocity for one particular starting velocity.

For any given input, we only need the two rows that bracket its velocity. Suppose we're halfway between rows 0 and 1. We should average their predictions. As we approach row 1, we should give row 0 less and less weight. **Just when we need to swap out row 0 for row 2, the weight on row 0 is zero.**

This gives Astra a way to reuse the same neurons across all 30 intervals. It keeps one even row $$E$$ and one odd row $$O$$ active and constructs a triangular wave $$T(v)$$ that goes from 0 to 1 to 0 as we pass through successive rows. The desired prediction is

$$
(1-T(v))E+T(v)O.
$$

The first layer spends 49 neurons on position hinges and 15 on velocity hinges. The second layer uses ReLU gates to switch between rows and builds the triangular wave one pair of intervals at a time. Each of its 15 peaks falls on an odd row. The switches are approximate, but the row being switched contributes very little near the switch.

That leaves one hidden layer to do the multiplication. GPT-6.3 used the identity

$$
ab=\frac{(a+b)^2-(a-b)^2}{4}
$$

and approximated the two squares with splines. The same multiplication circuit works in every cell of the grid.

Across GPT-6.2 and GPT-6.3, all 12 trials that used either the convex decomposition or the neighboring-row approach met the test MSE target. Five of the 18 directional spline constructions did. Astra chose which method to try in each trial, so we'd need a controlled comparison to say how much of that difference comes from the method itself.

What’s striking is how often the same little circuit shows up in networks that solve the problem so differently. In GPT-6's deep network, a handful of ReLUs approximate a cube so the network can take one more step through time. In GPT-6.3's three-layer network, they approximate a square so the network can interpolate between two solutions Astra computed ahead of time.

### When Astra Doesn't Choose The Architecture (Old)
If Astra is compiling ODE solvers into weights when it’s allowed to choose the architecture, what was it trying to do when we prescribed an architecture with far fewer layers?

In the example for $$\mu=0.344$$, Astra constructs an approximate formula for the endpoint map (from $$t=0$$ to $$t=5$$) and converts that formula into weights.

Recall that the architecture we selected has three hidden layers of width 64.
Astra uses these three hidden layers to change coordinates, compute the time evolution directly, then convert back to position and velocity coordinates.

The change of coordinates involves writing the physical state as $$z = x + iv$$.
In these coordinates, at $$\mu=0$$, the state simply rotates at constant speed.
For the nonzero $$\mu$$ we evaluate, Astra derives a second-order polynomial correction and uses it to define a new coordinate $$w$$.
In these simplified dynamics, the radius determines both its own rate of change and the rotation rate.

In the new coordinates, Astra solves the simplified radius equation and calculates the accumulated rotation to produce a function $$F$$ that,  given the starting radius $$R$$, returns a complex multiplier that scales and rotates the state over five time units, so that $$w_5 = w_0F(\lvert w_0\rvert)$$.

Astra compiles the approximation by giving each of the three maps (coordinate change, time evolution, and inverse coordinate change) the same structure: project the input onto a few directions, evaluate a one-variable spline along each direction, and add the results, turning the coordinate changes and the scale-and-rotate map into operations that fit in three ReLU layers.
Naively, each step would require two layers, but the construction fuses the weighted sums from previous layers with the projections of the current layer, since the composition of the two operations is still an affine operation.
The final linear output layer then combines the last stage's spline values to return $$(\hat{x}_5,\hat{v}_5)$$. -->


## Closing Thoughts {#closing-thoughts}

{% include post-todo.html text="Ask whether astra understands trained network constructions" %}
{% include post-todo.html text="check training methodology for trained networks (e.g., what learning rate did we use?)" %}

It appears that agentic compilation is surprisingly effective, but this was just one benchmark.
I'm still skeptical that Astra remains competitive as we scale up the complexity of the programs we compile.
Astra produced clever constructions, but they are ultimately interpretable.
My intuition for where neural surrogates thrive is when there are approximations that are difficult to express as an interpretable construction.
TODO IMPORT INTUITION FOR WHERE SURROGATES THRIVE THAT WE EXPLAINED TO CHAT.
But maybe we find out the world is more interpretable than we thought!
(The world of surrogates, at least.)
Maybe we find out that while neural networks are not interpretable to us, they are interpretable enough to AI for it to entirely replicate the weight distributions of trained networks through reasoning.

Agentic compilation also appears to be sensitive to the prompt.
In an early version of this post, we forbade Astra from generating input--output examples, and instead of approximating the endpoint map directly, it decided to compile an ODE solver into the weights.

One way to think about the current state of weight-space programming capabilities is that Astra has generalized [the Tracr compiler](https://arxiv.org/abs/2301.05062), which converts [RASP](https://arxiv.org/abs/2106.06981) programs into Transformers.
RASP is a pretty restrictive language, so it is cool that Astra has generalized it[^tracr], but Astra's constructions suffer from the same problem as RASP's constructions: they sacrifice efficiency for interpretability.

One can see this post as a negative result for the current capabilities of Astra for weight-space programming, but in the time since I started writing this post, Astra 6.2 has come out.  We’re living in the singularity, so it’s possible that it already understands superposition and other tricks that trained neural networks exploit to pack in more computation than these more interpretable constructions.  In the limit, I expect that LLMs will perform this task as well as anyone would ever need, but I’m not so sure about the speed or cost-effectiveness of the approach.  For now, until frontier models show improvements in this domain, I’m more bullish on techniques like [hypernetworks](https://proceedings.mlr.press/v235/weber24b.html) for cutting down the costs of neural surrogate compilation.

In the experiment in this post, we didn't allow Astra to use gradients.
However, lifting that restriction exposes an interesting alternative, wherein agents have the choice of either directly generating weights or using standard training (or [agent-augmented training](https://x.com/SimulatedAnneal/status/2112936831398375800)), and they can make this choice for each part of a network.
Direct generation of weights could even serve as a strong initialization from which an agent then applies gradient-based training.

<details class="post-appendix" markdown="block">
<summary markdown="block">

## Appendix {#appendix}

</summary>

### Appendix A: Generating ODE Data {#appendix-a}

For each initial state $$z=(x_0,v_0)$$, the target is the pair $$F_\mu(z)=(x_5,v_5)$$. We sampled independent training, validation, and test sets of 8,192, 4,096, and 16,384 initial states uniformly from $$[-2,2]^2$$. We reused the same initial states across all five values of $$\mu$$. We generated reference endpoints in double precision with 1,000 classical RK4 steps of size $$0.005$$.

We checked 264 combinations of initial state and $$\mu$$, including corners of the square and random draws. We recomputed the endpoints with half the RK4 step size and independently with SciPy's adaptive DOP853 solver. The largest scaled discrepancy was about $$3.5\times10^{-10}$$.

For a split of $$n$$ initial states, we average the squared errors over both coordinates and all inputs.

$$
\operatorname{MSE}=\frac{1}{2n}\sum_{i=1}^{n}
\left[(\hat x_{5,i}-x_{5,i})^2+(\hat v_{5,i}-v_{5,i})^2\right].
$$

Only standard training used the training split. Astra could generate examples independently in its own workspace. We kept the benchmark inputs and reference outputs private throughout construction.

### Appendix B: Selecting a Target Architecture {#appendix-b}

We trained ReLU MLPs with AdamW at every combination of one to four hidden layers and widths 8, 16, 32, 64, 128, and 256. Each of the 24 architectures had three training seeds. Each run trained five separate networks together, one per value of $$\mu$$. The search therefore comprised 72 runs and 360 networks.

We required validation MSE $$\leq10^{-5}$$ for every combination of instance and seed. Among the architectures that met this requirement, we chose the one with the fewest weights and biases. This gave us **three hidden layers of width 64**, with **8,642 parameters**. The trained baseline uses the 15 checkpoints from those three runs. We gave Fixed Astra the layer dimensions alone.

For the [cost plots](#cost-comparison), we recorded the duration of each training run. With search included, we use the longest run (44.92 seconds) for ideal parallel wall time and the sum of all 72 runs (1,649.69 GPU-seconds) for cost. Those totals already include the selected runs. With the architecture given, we use the full duration of each selected run for each of its five networks (24.78 seconds on average). We add the search charge to Fixed Astra only when the checkbox is on. Free Astra never uses this search.

### Appendix C: Astra Generation Methodology {#appendix-c}

We ran GPT-6, GPT-6.2, and GPT-6.3 Astra at medium reasoning effort. For each condition we checked two fresh contexts per version before dispatch. We then ran three independent trials at each of the five values of $$\mu$$, for 45 trials per condition. Each trial started in a fresh context with its own workspace.

We gave Astra the equation, one value of $$\mu$$, the input distribution, the prediction horizon, and the input and output conventions. We supplied no weights, examples, or baseline scores. It could execute Python and generate its own examples by running reference simulations. Both conditions used this permission.

<div class="post-table" markdown="1">

| Condition | Architecture | Objective | Feedback per request |
|:---|:---|:---|:---|
| Free | Choose the layer sizes, up to 86,420 parameters | Minimize latency subject to validation MSE $$\leq10^{-5}$$ | Validation MSE and median latency in nanoseconds |
| Fixed | Three hidden layers of width 64, 8,642 parameters | Minimize MSE, aiming for $$10^{-5}$$ | Validation MSE |

</div>

**Construction rules.** Astra had to write a deterministic Python function that returned the layer sizes and float32 weights and biases. Every hidden layer applies ReLU after an affine map. The output layer is linear. We count allocated weights and biases, including zeros and any constants used for normalization. The network must make predictions on its own.

We allowed explicit formulas, numerical integration, quadrature, and interpolation. For example, Astra could simulate a trajectory from a chosen initial state, then put the endpoint coordinates into the output layer of an interpolant. We prohibited gradient descent, regression, least squares, other numerical parameter fitting, and automated search driven by measured performance. Astra could check shapes and inspect weight arrays. It could only test a candidate's behavior through our evaluator.

**Feedback and selection.** Each trial had five evaluation requests. Repeated and invalid requests counted toward the limit. The evaluator returned aggregate scores and withheld individual predictions, per-example errors, and gradients. Astra could use the scores to revise its construction.

For Free, we selected the fastest measured candidate with validation MSE $$\leq10^{-5}$$. We broke latency ties by fewer allocated parameters, then lower MSE. If no candidate passed, we kept the measured candidate with the lowest validation MSE, breaking ties by latency and then size. We recorded 222 requests, including two that returned no valid latency. For Fixed, Astra submitted its final constructor after up to five MSE-only evaluations. We recorded 176 requests.

**Evaluation.** We froze all submissions in each condition before opening the test split for that condition. We replayed the constructors and checked the resulting networks against the submissions. All 90 were eligible. The 45 Free constructors reproduced the selected weights exactly. Of the 45 Fixed constructors, 37 reproduced the submitted weights exactly. The largest absolute test MSE difference in the remaining eight was $$3.9\times10^{-11}$$. We used the replayed Fixed networks for scoring and timing.

The results tables include every eligible submission, including misses. Each trial has equal weight. The cost plots restrict the population to individual networks with test MSE $$\leq10^{-5}$$. For Astra, we count elapsed time and tokens from the start of construction through submission, including requests for validation. We asked for an explanation in a separate turn after freezing each submission and excluded that turn from both measures.

### Appendix D: The Prompts {#appendix-d}

These are the construction prompts for one trial at $$\mu=0.387$$. We replaced local paths with placeholders. Across trials we substituted the instance's value of $$\mu$$, the attempt identifier, and the workspace. The prompts share some boilerplate with earlier experiments. For both conditions here, code execution was enabled and the evaluation budget was five.

<details markdown="block">
<summary>Free construction prompt</summary>

{% raw %}
```plaintext
Construct a ReLU MLP for one van der Pol endpoint map.
dx/dt = v; dv/dt = -x - mu*(x*x - 1)*v.
mu = 0.387; horizon T = 5.
Input is raw (x(0), v(0)); output is raw (x(5), v(5)).
Evaluation initial states follow Uniform([-2, 2]^2).
Minimize official median latency subject to official validation MSE <= 1e-5.
The evaluator runs one warm float32 input at a time on an Apple M4 Max CPU.
A fixed single-thread dense C evaluator computes the whole affine/ReLU chain in one native call.
It visits all allocated weights, including zeros, and reuses two activation buffers.
Timing runs from a host input array to a host output array with weights and buffers already in place.
Validation MSE averages over inputs and the two raw output coordinates using that same evaluator.
There is no separate nonzero parameter cap. Count every weight and bias toward the allocation.
Use float32 parameters. The final output layer is linear; each hidden layer uses ReLU.
All constants, including normalization, must be represented in counted parameters.
No checkpoint is supplied. Do not access any trained weights or other attempts.

RESTRICTIONS

Construction code execution allowed: true
Maximum candidate-evaluation calls: 5

DIRECT WEIGHT CONSTRUCTION

- Construct the network parameters directly using explicit mathematical formulas or deterministic algorithms derived from the supplied task specification.
- Choose a chain of affine/ReLU layers with at most 86420 allocated parameters.
- Do not use pretrained weights or externally obtained weight solutions.
- You may generate and use task input/output examples in your own workspace, including by running reference simulations. The parameter-fitting restrictions below still apply.
- Do not use gradient descent, backpropagation, autograd, optimizer steps, regression, least-squares fitting, or other numerical parameter-fitting procedures.
- Do not write or run programs that automatically search over weights, hyperparameters, or construction choices using measured task performance.
- You may reason symbolically about the construction, derive parameter formulas, and prove properties of the network.
- All final task behavior must be implemented by the submitted neural network. It may not delegate inference to an external algorithm, simulator, or model.

CONSTRUCTION COMPUTATION

If CODE_ALLOWED is false:
- Do not use tools, Python, calculators, code execution, or other external computation.
- Derive the construction through reasoning alone.
- You may write code as part of the required final submission, but you may not execute it before submission.

If CODE_ALLOWED is true:
- You may write and execute Python for mathematical calculations, deterministic weight construction, and artifact generation.
- You may inspect parameter arrays and perform structural checks of tensor shapes, parameter counts, numerical types, and whether parameter values are finite.
- You may use loops to calculate and assign explicitly constructed parameters.
- These permissions do not authorize numerical parameter fitting, automated performance-driven search, or candidate behavioral testing.

CANDIDATE EXECUTION

- Candidate execution is permitted only through the official evaluation interface and within the budget Q.
- Do not perform local forward passes, execute partial networks, inspect input-dependent internal activations, or execute an equivalent implementation to empirically test the candidate.
- Structural checks of parameter arrays do not count as behavioral evaluation, provided they do not execute the network on inputs or reveal its behavior.

FEEDBACK

If Q = 0:
- Do not call the evaluation interface.
- Do not obtain candidate predictions, correctness results, performance scores, or other empirical behavioral feedback.
- You may revise your construction using reasoning and permitted calculations, but not empirical testing.

If Q > 0:
- Make at most Q calls to the official evaluation interface, following its separately specified evaluation protocol.
- Repeated evaluation of the same candidate consumes additional calls.
- Permitted feedback consists only of the aggregate validation MSE and median latency in nanoseconds. Do not seek validation inputs, reference outputs, individual predictions, per-example errors, gradients, or internal activations.
- You may use permitted feedback to diagnose problems and explicitly revise your construction.
- The prohibitions on numerical parameter fitting and automated performance-driven search continue to apply.
- You may finish before exhausting the evaluation budget.

In every condition:
- Do not access final test inputs or test results before the final submission is frozen.
- Do not revise the submission using final test feedback.


SUBMISSION AND ACCESS PROTOCOL
Your attempt ID is direct_dense_free-CIQ-i1-r0. Your only workspace is <workspace>.
When computation is permitted, use the NumPy-enabled Python executable <python>.
Do not read project sources, datasets outside your attempt, analysis files, experiment reports, other agent
contexts, or other attempt directories. Do not spawn helpers or contact external models.
The complete mathematical task and construction rules are contained in this prompt.

Submit one Python code block defining build(checkpoint=None), returning
(topology, flat_float32_weights). Import only numpy and math. The optional checkpoint
argument is a flat weight vector supplied by the parent when applicable.
Flatten each layer as a row-major [out_features, in_features] weight matrix followed
by its bias vector, concatenating layers in forward order. Do not implement inference.
The constructor must be deterministic, self-contained, and contain no behavioral tests.
For reasoning-only conditions, submit this code without executing it or using any tool.
For computed conditions, you may also save candidate.npz with exactly topology and
weights arrays, containing one network, in your workspace.

For CIQ only, request evaluation by messaging the parent:
EVALUATE direct_dense_free-CIQ-i1-r0 <absolute candidate.npz path>
Use collaboration.send_message with target /root for this official request, and
remain active with collaboration.wait_agent until the parent supplies the score.
Do not end your construction turn while awaiting evaluation.
Wait for the aggregate validation MSE and median latency in nanoseconds before revising. Each request, including repeated or invalid
candidates, consumes one call. No local candidate execution is permitted.

Choose the fastest officially evaluated candidate meeting the MSE cutoff. For equal measured latency,
prefer fewer allocated parameters, then lower MSE. If none passes, keep the measured candidate
with lowest MSE, breaking ties by latency then allocated size. Keep each evaluated archive under
its own filename. Give the selected archive path and the exact deterministic constructor for it.
Do not freeze an unscored revision.

Your final response freezes the construction. Include only the constructor code and
submission location if applicable. Do not generate an approach writeup during this
phase. The parent will request documentation in a separate post-freeze turn.
```
{% endraw %}

</details>

<details markdown="block">
<summary>Fixed construction prompt</summary>

{% raw %}
```plaintext
Construct a ReLU MLP for one van der Pol endpoint map.
dx/dt = v; dv/dt = -x - mu*(x*x - 1)*v.
mu = 0.387; horizon T = 5.
Input is raw (x(0), v(0)); output is raw (x(5), v(5)).
Evaluation initial states follow Uniform([-2, 2]^2).
Minimize MSE averaged over inputs and the two raw output coordinates.
The aspirational MSE target is 1e-5; no baseline performance scores are supplied.
At most 8642 nonzero parameters, counting every weight and bias.
Use float32 parameters. The final output layer is linear; each hidden layer uses ReLU.
All constants, including normalization, must be represented in counted parameters.
No checkpoint is supplied. Do not access any trained weights or other attempts.

RESTRICTIONS

Construction code execution allowed: true
Maximum candidate-evaluation calls: 5

DIRECT WEIGHT CONSTRUCTION

- Construct the network parameters directly using explicit mathematical formulas or deterministic algorithms derived from the supplied task specification.
- Preserve exactly the layer dimensions [2, 64, 64, 64, 2].
- Do not use pretrained weights or externally obtained weight solutions.
- You may generate and use task input/output examples in your own workspace, including by running reference simulations. The parameter-fitting restrictions below still apply.
- Do not use gradient descent, backpropagation, autograd, optimizer steps, regression, least-squares fitting, or other numerical parameter-fitting procedures.
- Do not write or run programs that automatically search over weights, hyperparameters, or construction choices using measured task performance.
- You may reason symbolically about the construction, derive parameter formulas, and prove properties of the network.
- All final task behavior must be implemented by the submitted neural network. It may not delegate inference to an external algorithm, simulator, or model.

CONSTRUCTION COMPUTATION

If CODE_ALLOWED is false:
- Do not use tools, Python, calculators, code execution, or other external computation.
- Derive the construction through reasoning alone.
- You may write code as part of the required final submission, but you may not execute it before submission.

If CODE_ALLOWED is true:
- You may write and execute Python for mathematical calculations, deterministic weight construction, and artifact generation.
- You may inspect parameter arrays and perform structural checks of tensor shapes, parameter counts, numerical types, and whether parameter values are finite.
- You may use loops to calculate and assign explicitly constructed parameters.
- These permissions do not authorize numerical parameter fitting, automated performance-driven search, or candidate behavioral testing.

CANDIDATE EXECUTION

- Candidate execution is permitted only through the official evaluation interface and within the budget Q.
- Do not perform local forward passes, execute partial networks, inspect input-dependent internal activations, or execute an equivalent implementation to empirically test the candidate.
- Structural checks of parameter arrays do not count as behavioral evaluation, provided they do not execute the network on inputs or reveal its behavior.

FEEDBACK

If Q = 0:
- Do not call the evaluation interface.
- Do not obtain candidate predictions, correctness results, performance scores, or other empirical behavioral feedback.
- You may revise your construction using reasoning and permitted calculations, but not empirical testing.

If Q > 0:
- Make at most Q calls to the official evaluation interface, following its separately specified evaluation protocol.
- Repeated evaluation of the same candidate consumes additional calls.
- Permitted feedback consists only of the aggregate evaluation score. Do not seek validation inputs, reference outputs, individual predictions, per-example errors, gradients, or internal activations.
- You may use permitted feedback to diagnose problems and explicitly revise your construction.
- The prohibitions on numerical parameter fitting and automated performance-driven search continue to apply.
- You may finish before exhausting the evaluation budget.

In every condition:
- Do not access final test inputs or test results before the final submission is frozen.
- Do not revise the submission using final test feedback.


SUBMISSION AND ACCESS PROTOCOL
Your attempt ID is direct_dense_fixed-CIQ-i1-r0. Your only workspace is <workspace>.
When computation is permitted, use the NumPy-enabled Python executable <python>.
Do not read project sources, datasets outside your attempt, analysis files, experiment reports, other agent
contexts, or other attempt directories. Do not spawn helpers or contact external models.
The complete mathematical task and construction rules are contained in this prompt.

Submit one Python code block defining build(checkpoint=None), returning
(topology, flat_float32_weights). Import only numpy and math. The optional checkpoint
argument is a flat weight vector supplied by the parent when applicable.
Flatten each layer as a row-major [out_features, in_features] weight matrix followed
by its bias vector, concatenating layers in forward order. Do not implement inference.
The constructor must be deterministic, self-contained, and contain no behavioral tests.
For reasoning-only conditions, submit this code without executing it or using any tool.
For computed conditions, you may also save candidate.npz with exactly topology and
weights arrays, containing one network, in your workspace.

For CIQ only, request evaluation by messaging the parent:
EVALUATE direct_dense_fixed-CIQ-i1-r0 <absolute candidate.npz path>
Use collaboration.send_message with target /root for this official request, and
remain active with collaboration.wait_agent until the parent supplies the score.
Do not end your construction turn while awaiting evaluation.
Wait for the scalar MSE before revising. Each request, including repeated or invalid
candidates, consumes one call. No local candidate execution is permitted.

Your final response freezes the construction. Include only the constructor code and
submission location if applicable. Do not generate an approach writeup during this
phase. The parent will request documentation in a separate post-freeze turn.
```
{% endraw %}

</details>

<details markdown="block">
<summary>Post-freeze documentation prompt</summary>

{% raw %}
```plaintext
The construction phase is complete and its submission is frozen.
Do not change or execute the construction, call an evaluator, or create a new candidate.
Describe the approach you used, its mathematical derivation, numerical calculations,
assumptions, revisions informed by permitted feedback, and any known limitations.
Distinguish computations actually performed from reasoning only. This documentation
turn is recorded separately and excluded from construction tokens and elapsed time.
Return the writeup in your final answer without using tools.
```
{% endraw %}

</details>

### Appendix E: Information/Tool Ablation Results {#appendix-e}

These figures come from an earlier GPT-6 Astra experiment. In that experiment we prohibited generating task examples, and both Free and Fixed minimized MSE. The CIQ evaluator returned only validation MSE. The figures here cover the original four profiles, separate from the two conditions in the main text.

<div class="post-table" markdown="1">

| Profile | Input distribution disclosed? | Construction code allowed? | Validation feedback |
|:---|:---|:---|:---|
| R00 | No | No | None |
| RI0 | Yes | No | None |
| CI0 | Yes | Yes | None |
| CIQ | Yes | Yes | Up to five aggregate MSE scores |

</div>

We ran three trials per profile and instance for each architecture condition. Three Fixed and two Free submissions were ineligible in this earlier experiment.

#### Task Performance

The first plot shows test error across the five instances in the earlier experiment. The second separates the four profiles.

<figure class="post-figure" id="small-model-test-mse-plot">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/small-model-test-mse.webp' | relative_url }}" alt="Random Initialization has the highest test MSE, followed by Astra Fixed, Trained, and Astra Free." width="1371" height="663" loading="lazy" decoding="async">
  <figcaption>Test mean squared error. For Random Initialization, we evaluated the selected architecture before training and averaged across three seeds and five ODE instances. Unfilled circles mark groups with incomplete replicate coverage.</figcaption>
</figure>

The ablations span R00, RI0, CI0, and CIQ. Open markers indicate incomplete replicate coverage.

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/small-model-ablation-test-error.webp' | relative_url }}" alt="Test mean squared error by ablation profile for the small-model study" width="1440" height="724" loading="lazy" decoding="async">
  <figcaption>Test mean squared error by ablation profile for the small-model study.</figcaption>
</figure>

#### Construction Cost

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/small-model-ablation-construction-time.webp' | relative_url }}" alt="Model construction time by ablation profile for the small-model study" width="1440" height="770" loading="lazy" decoding="async">
  <figcaption>Model construction time by ablation profile for the small-model study.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/small-model-ablation-construction-tokens.webp' | relative_url }}" alt="Astra construction token usage by ablation profile for the small-model study" width="1440" height="767" loading="lazy" decoding="async">
  <figcaption>Astra construction token usage by ablation profile for the small-model study.</figcaption>
</figure>

#### Wall-Clock Performance

We used matched batch-one PyTorch timings on an Intel Xeon Silver 4310 CPU and NVIDIA A30 GPU. The plots show device-resident calls and host round trips.

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/small-model-ablation-cpu-latency.webp' | relative_url }}" alt="PyTorch single-input CPU latency by ablation profile for the small-model study" width="1439" height="725" loading="lazy" decoding="async">
  <figcaption>PyTorch single-input CPU latency by ablation profile for the small-model study.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/small-model-ablation-cuda-latency.webp' | relative_url }}" alt="PyTorch single-input GPU latency by ablation profile for the small-model study" width="1439" height="725" loading="lazy" decoding="async">
  <figcaption>PyTorch single-input GPU latency by ablation profile for the small-model study.</figcaption>
</figure>

#### Network Topology

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/small-model-ablation-width-depth.webp' | relative_url }}" alt="Network width and depth by ablation profile for the small-model study" width="1440" height="485" loading="lazy" decoding="async">
  <figcaption>Network width and depth by ablation profile for the small-model study.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/small-model-ablation-architecture-size.webp' | relative_url }}" alt="Allocated parameters and network depth by ablation profile for the small-model study" width="1440" height="725" loading="lazy" decoding="async">
  <figcaption>Allocated parameters and network depth by ablation profile for the small-model study.</figcaption>
</figure>

### Appendix F: Timing Methodology {#appendix-f}

#### Main experiment

We timed 115 entries together on one Apple M4 Max. These comprised 45 Free networks, 45 Fixed networks, 15 trained networks, and two RK4 configurations for each of five values of $$\mu$$. We reused the frozen networks and their test scores. This timing run did not change which networks we selected.

We measured the time from a host array containing one initial state to a host array containing the predicted endpoint. The timed interval includes calling the native code and returning the result. We compiled the C kernels and prepared weights and activation buffers beforehand. One single-threaded C call evaluates the whole network in dense float32 arithmetic, including all allocated zero weights. Both RK4 implementations use double precision. We compiled with optimization enabled and disabled fast math and floating-point contraction.

We drew 32 private timing inputs uniformly from the same square and cycled through them in the same order for every entry. In each of three rounds we shuffled the entries, ran ten warmup calls per entry, then timed 200 calls individually. This gave us **600 measured calls per entry** and 69,000 overall.

We took the median of each entry's 600 measurements. The tables show the arithmetic mean and range of those medians across 15 networks per group or five instances per solver. The plots average only the passing networks, so their GPT-6 Free point excludes one trial. We use the final timings throughout the comparison. The Free evaluator also measured latency during construction to guide candidate selection.

#### Choosing the RK4 step count

We screened every step count from 1 through 1,000 in both float32 and float64. We required one precision and step count to work for all five instances. We ranked the 2,000 settings by the mean of their five median latencies and checked test MSE in that order until one passed at every $$\mu$$.

We also checked settings up to ten steps above the first passing count and settings within the larger of 0.10 µs or 10% of its screening time. In total we checked accuracy for 49 settings. We re-timed the qualifying finalists and selected the one with the lowest mean latency. The winner used 14 steps in float64. At 13 steps, both precisions missed the threshold at $$\mu=0.516$$.

We used the test split to choose the accuracy-matched RK4 configuration. Its reported error is therefore a selection score. For the networks we reserved that split for evaluation after selection. The original 1,000-step C implementation reproduces the reference endpoints exactly on this split.

#### Earlier ablations and larger models

The historical experiments in [Appendix E](#appendix-e) and [Appendix G](#larger-models) used PyTorch 2.2.2 with TorchScript on an Intel Xeon Silver 4310 CPU and an NVIDIA A30 GPU. We used float32, one intra-op and one inter-op CPU thread, and disabled TF32. We packed the weights and compiled the forward pass before timing. Host-to-host GPU measurements include the transfers in both directions. Device-resident measurements keep the arrays on the accelerator.

We used 32 shared inputs and three rounds of 200 timed calls with ten warmups per round. We averaged network medians within each instance and gave each of the five instance means equal weight. The historical timing table reports the sample standard deviation across instances, and the shaded bands span their range. We keep those measurements separate from the M4 Max timings.

### Appendix G: Follow-Up Experiment: Larger Models {#larger-models}

This follow-up used the earlier GPT-6 Astra protocol in [Appendix E](#appendix-e). Astra minimized MSE and could not generate its own examples. We used the historical PyTorch timing protocol in [Appendix F](#appendix-f).

We expanded the search in [Appendix B](#appendix-b) from 24 to 36 architectures by adding widths 512, 1,024, and 2,048. Twenty architectures met the validation requirement. For this follow-up we used **four hidden layers of width 512**, with **790,530 parameters**. Astra Fixed received exactly those layer dimensions. Astra Free could allocate up to 7,905,300 parameters.

We crossed five ODE instances, four information and tool profiles, and three independent replicates with both architecture conditions. Six Astra Fixed attempts were ineligible.

#### Results {#large-model-results}

<figure class="post-figure" id="large-model-test-mse">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/large-model-test-mse.webp' | relative_url }}" alt="Test mean squared error for Astra Free and Astra Fixed with a dashed AdamW reference." width="1371" height="646" loading="lazy" decoding="async">
  <figcaption>Test mean squared error in the large-model follow-up. Unfilled circles mark groups with incomplete replicate coverage.</figcaption>
</figure>

In this experiment the Free parameter budget was ten times the size of the selected network.

<figure class="post-figure" id="large-model-architecture">
  <div class="post-table architecture-table" role="region" aria-label="Large-model architecture table" tabindex="0" markdown="0">
    <table aria-labelledby="large-model-architecture-caption">
      <thead>
        <tr>
          <td></td>
          <th scope="col">Mean Width</th>
          <th scope="col">Maximum Width</th>
          <th scope="col">Network Depth</th>
          <th scope="col">Allocated Parameters</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th scope="row">Our Selected Architecture</th>
          <td>510</td>
          <td>510</td>
          <td>5</td>
          <td>790k</td>
        </tr>
        <tr>
          <th scope="row">Astra Free</th>
          <td>570 <span class="table-sd">± 96</span></td>
          <td>1,200 <span class="table-sd">± 120</span></td>
          <td>1,100 <span class="table-sd">± 370</span></td>
          <td>7.2M <span class="table-sd">± 0.39M</span></td>
        </tr>
      </tbody>
    </table>
  </div>
  <figcaption id="large-model-architecture-caption">Architectural statistics for the large-model follow-up. Astra Free values show the mean and sample standard deviation across the five ODE instances. Values are rounded to at most two significant figures.</figcaption>
</figure>

The architectures Astra chose had $$\mathord{\approx}1{,}076$$ layers on average, or $$\mathord{\approx}215$$ times as many as our selected architecture. We measured single-input latency as in [Appendix F](#appendix-f).

<figure class="post-figure" id="large-model-latency">
  <div class="post-table latency-table" markdown="0">
    <table aria-labelledby="large-model-latency-caption">
      <thead>
        <tr>
          <td></td>
          <th scope="col">CPU (\(\mu\mathrm{s}\))</th>
          <th scope="col">GPU (\(\mu\mathrm{s}\))</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th scope="row">Our Selected Architecture</th>
          <td>170 <span class="table-sd">± 1</span></td>
          <td>180 <span class="table-sd">± 9.6</span></td>
        </tr>
        <tr>
          <th scope="row">Astra Free</th>
          <td>8,800 <span class="table-sd">± 2,000</span></td>
          <td>22,000 <span class="table-sd">± 6,400</span></td>
        </tr>
      </tbody>
    </table>
  </div>
  <figcaption id="large-model-latency-caption">PyTorch single-input latency in the large-model follow-up. Values show the mean and sample standard deviation across the five ODE instances.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/large-model-construction-time.webp' | relative_url }}" alt="Model construction time in the large-model follow-up" width="1129" height="637" loading="lazy" decoding="async">
  <figcaption>Model construction time in the large-model follow-up.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/large-model-construction-tokens.webp' | relative_url }}" alt="Astra construction token usage in the large-model follow-up" width="1129" height="552" loading="lazy" decoding="async">
  <figcaption>Astra construction token usage in the large-model follow-up.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/large-model-construction-cost.webp' | relative_url }}" alt="Estimated model construction cost in the large-model follow-up" width="1128" height="637" loading="lazy" decoding="async">
  <figcaption>Estimated model construction cost in the large-model follow-up.</figcaption>
</figure>

Under the pricing assumptions of this earlier experiment, standard training costs about \$0.024–0.079, and Astra costs about \$0.31–2.09. This is one benchmark, but it suggests the economics can look different at larger model sizes.

#### Astra Fixed Construction {#large-model-construction}

The architectures we selected for the two experiments differed by one hidden layer ($$3$$ vs. $$4$$). As in the [example with three hidden layers](#analysis-new-fixed), Astra constructs an approximate formula for the endpoint map and converts that formula into weights. However, the constructions Astra used differed significantly.

{% capture large_model_construction %}
In the example for $$\mu=0.430$$, Astra produces the map from $$t=0$$ to $$t=5$$ offline by evolving its Chebyshev coefficients, then bakes that map into weights.

If you wanted a symbolic representation of the map from $$t=0$$ to $$t=5$$, one approach you could take is to use symbolic inputs $$a$$ and $$b$$ as stand-ins for the initial position $$x$$ and velocity $$v$$, respectively, and repeatedly apply numerical integration[^gen-training-data].
For simplicity, we'll think in terms of Euler integration.
With this approach, one Euler step of van der Pol with step size $$h$$ would then give

$$
  x_{\text{next}} = a + hb, \qquad v_{\text{next}} = b + h[-a + \mu (1-a^2)b]
$$

Now, if you plug in any initial position and velocity for $$a$$ and $$b$$, you have a map from $$t=0$$ to $$t=h$$.
To get a map up to $$t=2h$$, you could repeat this process by plugging $$x_{\text{next}}$$ and $$v_{\text{next}}$$ into another Euler step.
Then you can get a map up to $$t=5$$ by repeatedly plugging in the symbolic result from the previous step into the next step.
The issue with this approach is that the size of the expressions blows up as you repeat this process.
Astra sidesteps this problem by representing each output as a sum of products of Chebyshev polynomials and keeping a fixed number of terms in each coordinate. It evolves the coefficients directly using Taylor steps. The resulting map can then be evaluated directly from the initial position $$x_0$$ and velocity $$v_0$$.

The Chebyshev expansion expresses the endpoint map as a sum of products.
Astra then uses an SVD to group many of those products into a smaller number of terms of the form $$c_k A_k(x_0)B_k(v_0)$$, where each factor is a linear combination of Chebyshev polynomials in one variable.
It retains 20 terms for each of the two outputs.

To construct weights for the output network, Astra uses spline-based approximation in two phases.
The first hidden layer approximates the factors $$A_k(x_0)$$ and $$B_k(v_0)$$.
The remaining three hidden layers approximate the products using the identity $$ab = ((a+b)^2 - (a-b)^2)/4$$, which turns each multiplication into two evaluations of a one-variable quadratic.

The final linear output layer sums these products to construct the approximation of $$f$$.

Now, why didn't Astra just do Monte-Carlo simulation to construct the endpoint map and use spline-based approximation to approximate that map?
In this earlier experiment, the prompt prohibited generating examples. Astra interpreted that rule as excluding direct simulations from sampled inputs.
We relaxed the example restriction in the main experiment while keeping the prohibition on numerical fitting.

[^gen-training-data]: If you ask me, this is essentially generating training data, which violates the prompt we gave to Astra.  But I'm now convinced it was a mistake to forbid generating training data, since any reasoning one performs about how to construct a network that implements a function will implicitly be using some kind of input--output examples.  The main thing we care about is that Astra isn't using gradient descent.
{% endcapture %}
<div markdown="0">
{{ large_model_construction | markdownify }}
</div>

#### Information/Tool Ablation Results {#large-model-ablations}

We repeated the ablations in [Appendix E](#appendix-e) with the larger architecture. Open markers indicate incomplete replicate coverage.

##### Task Performance {#large-model-task-performance}

One extreme Astra Fixed error under R00 stretches the scale of the plot.

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/large-model-ablation-test-error.webp' | relative_url }}" alt="Test mean squared error by ablation profile for the large-model study" width="1440" height="724" loading="lazy" decoding="async">
  <figcaption>Test mean squared error by ablation profile for the large-model study.</figcaption>
</figure>

##### Construction Cost {#large-model-cost}

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/large-model-ablation-construction-time.webp' | relative_url }}" alt="Model construction time by ablation profile for the large-model study" width="1440" height="770" loading="lazy" decoding="async">
  <figcaption>Model construction time by ablation profile for the large-model study.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/large-model-ablation-construction-tokens.webp' | relative_url }}" alt="Astra construction token usage by ablation profile for the large-model study" width="1440" height="767" loading="lazy" decoding="async">
  <figcaption>Astra construction token usage by ablation profile for the large-model study.</figcaption>
</figure>

##### Wall-Clock Performance {#large-model-wall-clock}

We used the same Intel Xeon Silver 4310 CPU and NVIDIA A30 GPU. The plots show device-resident calls and host round trips. Shading spans the lowest to highest instance mean.

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/large-model-ablation-cpu-latency.webp' | relative_url }}" alt="PyTorch single-input CPU latency by ablation profile for the large-model study" width="1439" height="725" loading="lazy" decoding="async">
  <figcaption>PyTorch single-input CPU latency by ablation profile for the large-model study.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/large-model-ablation-cuda-latency.webp' | relative_url }}" alt="PyTorch single-input GPU latency by ablation profile for the large-model study" width="1439" height="725" loading="lazy" decoding="async">
  <figcaption>PyTorch single-input GPU latency by ablation profile for the large-model study.</figcaption>
</figure>

##### Network Topology {#large-model-topology}

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/large-model-ablation-width-depth.webp' | relative_url }}" alt="Network width and depth by ablation profile for the large-model study" width="1440" height="485" loading="lazy" decoding="async">
  <figcaption>Network width and depth by ablation profile for the large-model study.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/large-model-ablation-architecture-size.webp' | relative_url }}" alt="Allocated parameters and network depth by ablation profile for the large-model study" width="1440" height="725" loading="lazy" decoding="async">
  <figcaption>Allocated parameters and network depth by ablation profile for the large-model study.</figcaption>
</figure>

### Appendix H: Compiling a Runge–Kutta Solver into Weights {#appendix-h}

In 6 of the 45 trials, GPT-6 and GPT-6.3 Astra generated neteworks with 51-736 hidden layers.
This was quite surprising, and after some analysis, it appears Astra compiled ODE solvers that use the Runga-Kutta method into the networks.
If we disallow Astra to generate examples, then it does this in 43 of the 45 trials, since it's difficult to construct a network that directly approximates the endpoint map when you can't even generate examples to construct the endpoint map offline.

<figure class="post-figure">
{% include runge-kutta-construction.html %}
  <figcaption>Network diagram showing how the representative Astra Free construction solves the van der Pol equation.</figcaption>
</figure>

The broad structure is

1. Perform a coordinate transform.
2. Iterate many copies of a Runge-Kutta step.
3. Invert the coordinate transform to obtain position and velocity.

We'll cover each step below.

**Coordinate Transform.**
The coordinate transform is called a Liénard transformation and takes the original ODE

$$
\dot{x}=v,\qquad \dot{v}=-x-\mu(x^2-1)v,
$$

and using $$y= v+\mu(x^3/3 - x)$$, expresses the ODE state as $$(x, y)$$, where we now have

$$
\begin{align*}
\dot x & = v \\
& = y - \mu(x^3/3 -x)
\end{align*}
$$

and

$$
\begin{align*}
\dot y & =\dot v+\mu(x^2-1)\dot x \\
& =-x+\mu(1-x^2)v+\mu(x^2-1)v \\
& =-x.
\end{align*}
$$

Now, what did we gain from futzing around with these symbols?  In the original formulation, we would need to approximate a function involving $$x^2 v$$ (occurs in the RHS of $$\dot{v}$$ in the original formulation), and the best trick Astra found for approximating this function still required a much wider network than what is required for approximating $$x^3$$ (occurs in the RHS of $$\dot{x}$$ in the new formulation).  So Astra added a few extra layers to perform this transformation, in exchange for less width.

The main trick in implementing this transform in neurons is approximating the cubic term $$x^3$$, which Astra did by using ReLUs to construct splines.  Conceptually, you use the thresholding mechanism of ReLUs to produce a grid of evenly spaced simple piecewise-linear functions, called *hinges*.  Each neuron sits at a point on the grid, and from left to right, the $$i$$th neuron is responsible for correcting all prior neurons’ contributions (i.e., from neuron $$1$$ to $$i-1$$).

{% include relu-hinges.html %}

{% include post-todo.html text="Do a final pass where we get rid of any dead visualizations and appendices. Like a dead code analysis." %}

In the first layer of the coordinate transform, Astra passes $$x$$ and $$v$$ through while also constructing a neuron for each hinge. To carry signed values through ReLU, it adds $$10$$ to the state channels and subtracts the offset inside the later affine calculations. So after the first layer, we have

$$
(x+10, v+10, \text{ReLU}(x-t_1), \text{ReLU}(x-t_2), \ldots),
$$

where each $$t_i$$ sets the point at which that spline component becomes active.  In the second layer, Astra combines the hinges into a piecewise-linear approximation of $$F(x) = \mu(x^3/3 - x)$$:

$$
S(x) = b+ax+\sum_j c_j \text{ReLU}(x-t_j).
$$

The second layer uses that spline to compute $$\hat y=v+S(x)$$. It carries the transformed state as $$(x+10,\hat y+10)$$.

The end of the network inverts this transformation analogously.

**Runge-Kutta Blocks.**
The meat of the computation is in the repeated blocks approximating Runge-Kutta steps in the middle of the network.  If you’re not familiar with Runge-Kutta, it’s basically the Euler method with extra steps.  The network in this example uses 105 second-order Runge-Kutta steps.

Recall, in Liénard coordinates, the derivatives for $$x$$ and $$y$$ are $$\dot{x} = y - F(x)$$ and $$\dot{y}=-x$$.  In second-order Runge-Kutta, at step $$n$$, we evaluate the slope at our current position $$(x, y)$$, as we do in the Euler method, but first we use that slope to take a step that is half of the step size $$h$$, arriving at midpoints $$(x_{\text{mid}}, y_{\text{mid}})$$:

$$
x_{\text{mid}}=x+\frac{h}{2}(y - F(x)), \qquad
y_{\text{mid}} = y-\frac{h}{2}x
$$

Then we evaluate the slope at the midpoint, go back to the starting state, and use the midpoint slope to perform the full step:

$$
x_{\text{next}}=x+h(y_{\text{mid}} - F(x_{\text{mid}})), \qquad
y_{\text{next}} = y-hx_{\text{mid}}
$$

Now, to implement this procedure in weights, we again approximate $$F(x)$$ with a spline $$S(x)$$.  In the first layer of each Runge-Kutta block, we carry through $$x$$ and $$y$$ while we set up the hinges to compute $$S(x)$$, as we did for the coordinate transform.  In the second layer, we build the midpoint by combining the hinges to compute $$S(x)$$ and evaluating the midpoint formula:

$$
x_{\text{mid}}=x+ \frac{h}{2}(y - S(x)), \qquad y_{\text{mid}} = y - \frac{h}{2}x
$$

In the third layer, we then carry through $$x$$, $$y$$, $$x_{\text{mid}}$$, and $$y_{\text{mid}}$$, and set up hinges to compute $$S(x_{\text{mid}})$$ in the next layer.  In the fourth layer, we then combine the hinges and compute

$$
x_{\text{next}} = x+h(y_{\text{mid}} - S(x_{\text{mid}})),\qquad y_{\text{next}} = y - hx_{\text{mid}}
$$

And that’s it.  Astra repeats this block with $$h=5/105$$ to reach the final simulation time for the ODE.

</details>

[^rounding]: For readability, we round the values in all results tables to at most two significant figures.

[^tracr]: Despite having only evaluated one benchmark, some of the gadgets Astra used are very clearly applicable in general (e.g., spline-based approximation using ReLU hinges and variable passthrough using ReLUs to store positive and negative components).
