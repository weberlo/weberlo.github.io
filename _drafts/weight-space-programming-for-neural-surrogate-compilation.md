---
layout: post
title: "Weight-Space Programming for Neural Surrogate Compilation"
permalink: /blog/weight-space-programming-for-neural-surrogate-compilation/
excerpt: "We asked Astra to construct neural networks that solve an ODE without training, then compared its networks with a trained baseline."
---

<link rel="stylesheet" href="{{ '/assets/weight-space-programming/post.css' | relative_url }}">
<script id="post-mathjax" defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js" integrity="sha384-KKWa9jJ1MZvssLeOoXG6FiOAZfAgmzsIIfw8BXwI9+kYm0lPCbC6yTQPBC00F1/L" crossorigin="anonymous"></script>

<ul class="post-authors" aria-label="Authors">
  <li>Logan Weber<br><small>MIT</small></li>
  <li>Michael Carbin<br><small>MIT</small></li>
</ul>

<div class="post-summary" id="tldr" markdown="1">

**<span aria-hidden="true">🤏</span> TL;DR**

We asked Astra to generate neural networks that simulate an ODE without any training and found it was able to complete this task, and it produced faster networks with each subsequent version of Astra.

We analyzed the constructions Astra used and found that the fastest networks exploited the same mathematics as CT scans to implement the target function using a single hidden layer.
In other constructions, Astra compiled ODE solvers into the weights using a number of hidden layers ranging from 51 to 736!

We compared Astra's constructions to those found by gradient-based training and found even the fastest construction produced by Astra was $$1.23\times$$ slower than the fastest network produced by gradient-based training.
However, the architecture search required by gradient-based training costs $$12\times$$ more than 6.3 Astra, suggesting hybrid methods as a promising approach.
We tested a hybrid method where we used the fastest network produced by Astra as an initialization for gradient-based training, and it achieved $$15\%$$ lower error than networks trained from random initialization.
</div>

**Contents**

* Contents
{:toc}

<script src="{{ '/assets/weight-space-programming/appendix.js' | relative_url }}" defer></script>
<link rel="stylesheet" href="{{ '/assets/weight-space-programming/reference-preview.css' | relative_url }}">
<script type="module" src="{{ '/assets/weight-space-programming/reference-preview.js' | relative_url }}"></script>

*[Weight-space learning](https://arxiv.org/abs/2603.10090)* is a nascent research area that treats neural network weights as a data modality, and recent results have shown that frontier language models are now capable of understanding and even producing weights, an approach called *[weight-space programming](https://rikiyat.github.io/blog/weight-space-programming/)*.
These results looked promising enough that we considered using agent-generated weights as an approach in our research area: *neural surrogate compilation*.

Neural surrogate compilation is the process of converting programs into neural networks that approximate the behavior of those programs.
We call the resulting neural networks *neural surrogates*.
It sounds like a strange idea, but there are practical benefits.
The three most compelling use cases are:
- **Speed.** For computations that tolerate some error, a neural surrogate can trade accuracy for faster execution.
- **Accuracy.** By fine-tuning a neural surrogate of a physical simulator on real-world measurements, we can obtain more accurate predictions than the original simulator produces.
- **Differentiability.** Even when the original program is nondifferentiable, we can use the gradients of its neural surrogate to search for inputs that maximize a specified objective.

Read [our group's survey paper](https://dl.acm.org/doi/10.1145/3486607.3486748) if you’re interested in how neural surrogates achieve these feats, because for the rest of the post, we're going to assume you’re on board with the program.

Before we begin in full, we want to put up a big disclaimer: **we’re not trying to achieve wall-clock speedups over the program we compile in this post**.
We’re going to look at a small-scale benchmark that serves as a microcosm of the setting where neural surrogates achieve speedups over programs, but the chief goal of this post is to assess the ability and cost-effectiveness of Astra for generating weights that implement a program's behavior.
We refer to this technique as *agentic compilation*.

## Agentic Compilation {#the-experiment}

We asked GPT-6, GPT-6.2, and GPT-6.3 Astra to construct neural networks that approximate the solution of an ordinary differential equation (ODE).
Our sole benchmark is the [van der Pol oscillator](https://en.wikipedia.org/wiki/Van_der_Pol_oscillator).
Its equations of motion are

$$
\dot{x}=v,\qquad \dot{v}=-x-\mu(x^2-1)v,
$$

where $$x$$ is the position and $$v$$ is the velocity.
This is a second-order ODE that is non-conservative and oscillatory with nonlinear damping.
It was originally created to model vacuum tube triode circuits in early radios.

<figure class="post-figure oscillator-figure" id="shape-of-motion">
  <div class="oscillator" data-oscillator role="group" aria-labelledby="oscillator-title" hidden>
    <strong class="oscillator-title" id="oscillator-title">Van der Pol Oscillator Visualization</strong>
    <div class="oscillator-start-info">
      <span>Drag the starting point or adjust \(\mu\) to see how the trajectory changes.</span>
      <output id="oscillator-start-state" aria-atomic="true">\(x_0 = {}\)<span data-start-x>1.50</span>, \(v_0 = {}\)<span data-start-v>0.00</span></output>
    </div>
    <div class="oscillator-mu">
      <output for="oscillator-mu" aria-live="off">\(\mu = {}\)<span data-mu-value>0.430</span></output>
      <span aria-hidden="true">0</span>
      <input id="oscillator-mu" type="range" data-mu min="0" max="1" step="any" value="0.430" aria-label="Damping parameter μ">
      <span aria-hidden="true">1</span>
    </div>
    <div class="oscillator-chart">
      <canvas role="img" aria-label="Phase-space plot of position x horizontally and velocity v vertically. The dot shows the state at the selected time. The diamond marks the endpoint."></canvas>
      <span class="oscillator-start" data-start aria-hidden="true"></span>
      <span class="oscillator-axis oscillator-axis-v" aria-hidden="true">Velocity \(v\)</span>
      <span class="oscillator-axis oscillator-axis-x" aria-hidden="true">Position \(x\)</span>
    </div>
    <div class="oscillator-controls">
      <button type="button" data-play>Play</button>
      <label class="oscillator-time">Time <input type="range" data-time min="0" max="5" step="0.005" value="0"></label>
      <output aria-live="off">\(t = {}\)<span data-clock>0.00 / 5.00</span></output>
    </div>
  </div>
  <img src="{{ '/assets/weight-space-programming/van-der-pol-single.png' | relative_url }}" alt="Van der Pol trajectory from position 1.5 and velocity 0 at μ = 0.430, plotted as velocity against position." width="1356" height="834" loading="lazy" decoding="async" data-oscillator-fallback>
  <figcaption>The arrows show the flow field for the selected value of \(\mu\), which defaults to \(0.430\).
  The diamond marks the state at \(t = 5\).
  The dashed box bounds the initial states used in the benchmark.</figcaption>
</figure>
<script type="module" src="{{ '/assets/weight-space-programming/oscillator-plot.js' | relative_url }}"></script>

We generated five instances of the van der Pol oscillator, one for each value of the damping parameter

$$\mu\in\{0.344,0.387,0.430,0.473,0.516\}.$$

The interface for the neural networks we construct is that each network takes an initial state $$(x,v)$$ and predicts the state five time units later.
We sampled initial states uniformly from $$[-2,2]^2$$.
[Appendix A](#appendix-a) gives more details.

We asked each version of Astra to construct the fastest ReLU MLP it could with validation MSE at most $$10^{-5}$$.
It had to compute the weights directly, without gradient descent, regression, or other numerical fitting, and it could evaluate up to five candidates per trial.
[Appendix B](#appendix-b) describes the selection rule, and [Appendix C](#appendix-c) gives the prompts.

We also timed two C implementations of the program that generates the reference answers.
The original uses 1,000 steps of fourth-order Runge–Kutta (RK4).
Then, as a comparison point to the generated surrogates, we constructed an accuracy-matched version that uses the fewest steps while still achieving a test MSE $$\leq 10^{-5}$$ for all five values of $$\mu$$.
[Appendix D](#appendix-d) describes the timing protocol and how we selected the step count.

**Results.**
GPT-6 Astra satisfied the accuracy constraint in all but one trial we ran, and GPT-6.2 and GPT-6.3 Astra satisfied the accuracy constraint in all trials we ran!

{% include table-ranges.html %}

<figure class="post-figure" id="small-model-fastest-ciq-comparison">
  <div class="post-table" markdown="0">
    <table aria-labelledby="small-model-fastest-ciq-comparison-caption">
      <thead>
        <tr>
          <th scope="col">Model</th>
          <th scope="col">Hidden Layers</th>
          <th scope="col">Hidden Width</th>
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
<figcaption id="small-model-fastest-ciq-comparison-caption">Cells show means.
For hidden width, we average the number of neurons across each network’s hidden layers, then average across networks.
Hover over, tap, or focus an underlined value to see its minimum and maximum.</figcaption>
</figure>

In both the number of parameters and the inference latency, there's a clear downward trend as we progress through versions of Astra.
The fastest network was produced by GPT-6.3 Astra.
It used only a single hidden layer with 220 neurons, and it achieved an inference latency of 1.3 µs.

## Analyzing Astra's Fastest Construction {#analysis-new-draft}

We looked through the programs Astra wrote to generate its weights and identified four distinct approaches.
The table below shows how often each version of Astra used each approach across 15 trials.

<figure class="post-figure" id="analysis-new-free-methods" markdown="1">
<div class="post-table" markdown="1">

| Construction Method | GPT-6 | GPT-6.2 | GPT-6.3 |
|:---|---:|---:|---:|
| Time stepping at inference | 4 | 0 | 2 |
| Triangular-grid interpolation | 9 | 0 | 0 |
| Polynomial ridge decomposition | 1 | 15 | 5 |
| Radon ridge decomposition | 1 | 0 | 8 |
| **Total** | **15** | **15** | **15** |

</div>
</figure>

<figure class="post-figure" id="astra-construction-methods">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/construction-methods.svg' | relative_url }}" alt="Four construction methods. A sequence of ten steps traces the oscillator’s motion. A triangle assigns 40%, 35%, and 25% of the weight to its vertices. Polynomial and Radon ridge decompositions produce the same dome." width="832" height="568" loading="lazy" decoding="async">
  <figcaption>
    <strong>A.</strong> During inference, each group of layers advances the oscillator by one time step.
    <strong>B.</strong> The network blends the simulated endpoints at three vertices according to where the input falls inside the triangle.
    <strong>C.</strong> Adding two polynomial ridges, one varying with position and the other with velocity, gives the simple dome shown here.
    <strong>D.</strong> To reconstruct the same dome, we integrate along parallel lines at many angles and filter each projection.
    The network adds the resulting ridges.
  </figcaption>
</figure>

The function we want our neural surrogate to approximate is the *endpoint map*.
For a fixed value of $$\mu$$, the endpoint map $$F: [-2,2]^2 \to \mathbb{R}^2$$ takes an initial state $$(x_0,v_0)$$ and returns the oscillator's state $$F(x_0,v_0)=(x_5,v_5)$$ five time units later.
For the remainder of this section, we'll hold $$\mu$$ fixed and write $$F$$ for $$F_\mu$$ and $$(x,v)$$ for $$(x_0,v_0)$$.
We'll write $$F_x$$ for the final position and $$F_v$$ for the final velocity.
The [earlier visualization](#shape-of-motion) of the van der Pol oscillator showed the final position and velocity $$F(x, v)$$ for a single initial state $$(x, v)$$, constituting a single value of the endpoint map.
The visualization below shows the final position (left panel) and velocity (right panel) for all initial states, depicting the entire endpoint map.

{% include endpoint-map.html %}

In six of the 45 trials, Astra constructed a network that implements an ODE solver in its weights, advancing the oscillator through time during inference (A).
[Appendix E](#appendix-e) walks through an example of this approach.

In the remaining 39 trials, Astra constructed a network that approximates the endpoint map directly (B–D).
The fastest of these constructions used Radon ridge decomposition (D) and required just one hidden layer.

### Radon Ridge Decomposition

Let's start our discussion of 6.3 Astra's approach by considering a naive approach first.
If our goal is to approximate the endpoint map---which varies in both $$x$$ and $$v$$---then why not perform a direct approximation of this multivariate function?

**A Naive Approach.**
That's what GPT-6 did, and it corresponds to the "triangular-grid interpolation" construction method in the table above.
In this approach, Astra first approximates the endpoint map offline by dividing the input region $$[-2, 2]^2$$ into a grid of evenly spaced points.
Then, for each grid point, it simulates the ODE forward to obtain the final state.

Now, say you want to know the final state for an initial condition $$(x, v)$$ that is between grid points.
First, you split each square in the grid along a diagonal, so you now have triangles.
Whichever triangle $$(x,v)$$ lands in, you interpolate the output values at its three vertices using the barycentric coordinates of $$(x,v)$$.

One way of conceptualizing this interpolation operation is to first suppose that each vertex has an associated [hat function](https://cseweb.ucsd.edu/~alchern/teaching/cse270_wi24/5-1FiniteElementExteriorCalculus.pdf#page=5), which evaluates to one at that vertex's coordinates and falls linearly to zero at its neighbors.
Evaluating the three hat functions at $$(x,v)$$ gives us the barycentric coordinates of that point.
Astra uses two hidden layers to evaluate the hat functions.
The output layer then uses those values to compute a weighted average of the endpoints at the three vertices.

**Aligning With The Natural Computation Structure.**
This approach works, but there are a few problems: (1) creating a hat function for each grid point uses a lot of neurons, which increases network width, and (2) evaluating these hat functions seems to require two hidden layers; we want a single hidden layer.
GPT-6.2 and 6.3 Astra achieved this goal by working backwards from the computation structure of a ReLU MLP.
For simplicity, let's focus on the final position $$x_5=F_x(x,v)$$.
A ReLU MLP with one hidden layer makes the prediction

$$
\hat{x}_5 = b_{\mathrm{out}} + \sum_{i=1}^n c_i \operatorname{ReLU}(\alpha_i x + \beta_i v + d_i),
$$

where $$n$$ is the number of neurons in the hidden layer.
We can view the expression $$\alpha_i x + \beta_i v$$ as being a projection $$s = \alpha_i x + \beta_i v$$ onto a single dimension.
So each hidden neuron is computing a projection, followed by a one-dimensional function $$\operatorname{ReLU}(s + d_i)$$.

Now suppose three neurons have identical incoming weights, so they all compute the projection $$s = \alpha x + \beta v$$, but they have different biases and outgoing weights.
Their combined contribution is a one-dimensional piecewise-linear function with three breakpoints.
We can write it as

$$
\phi(s) = c_1\operatorname{ReLU}(s+d_1) + c_2\operatorname{ReLU}(s+d_2) + c_3\operatorname{ReLU}(s+d_3).
$$

Neuron $$i$$ becomes active when $$s+d_i>0$$, so its breakpoint is at $$r_i=-d_i$$.
In the regions where neuron $$i$$ is active, its outgoing weight $$c_i$$ contributes to the slope in that region.

{% include projection-and-spline.html %}

Now imagine we have $$k$$ groups of neurons, each group sharing a different projection $$s_j = \alpha_j x + \beta_j v$$.
The network's prediction is then

$$
\hat x_5 = b_{\mathrm{out}} + \sum_{j=1}^k \phi_j(s_j).
$$

So Astra reasoned that if it can mathematically decompose the endpoint map into a sum of one-dimensional piecewise-linear functions along different projections, then it immediately knows how to express that decomposition as a neural network.
And because every neuron operates directly on the original input, the entire construction fits into one hidden layer.

**Finding the One-Dimensional Functions.**
It turns out there's a well-established mathematical technique for decomposing a multivariate function into a sum of univariate functions evaluated along different projections.
It's the same technique used to reconstruct images from CT scans.
Astra uses a technique called *filtered backprojection* to compute an offline approximation of the form

$$F_x(x,v)\approx\sum_{j=1}^{13}g_j(s_j),$$

where $$s_j = \alpha_j x + \beta_j v$$ with $$\alpha_j = \cos\theta_j$$ and $$\beta_j = \sin\theta_j$$, and each $$g_j$$ is a function of a single variable.
If you're not familiar with the Radon transform or filtered backprojection, we've put together a primer in [Appendix F](#appendix-f).
Now all Astra has to do is approximate each of these one-dimensional functions with a collection of ReLU neurons.

**Piecewise-Linear Approximation With Neurons.**
Earlier, we saw how a collection of ReLU neurons can implement a piecewise-linear function.
Astra now faces the inverse problem.
Given a piecewise-linear approximation of each of its 13 one-dimensional functions, we need to set the weights of the neurons to realize that approximation.
Recall the example from our [earlier visualization](#projection-and-spline).
With the default weights, the successive slopes of the function were 0, 2, −1, and 0.
But the outgoing weights were 2, −3, and 1.
The reason is that once a ReLU neuron becomes active, it continues contributing to the slope of every subsequent segment, so each neuron's outgoing weight must equal the change in slope at its breakpoint.
To go from a slope of 2 to a slope of −1, for example, the second neuron must contribute a slope of −3.

More generally, suppose our piecewise-linear approximation of the filtered projection at angle $$\theta_j$$ has breakpoints $$r_{1,j},\ldots,r_{n_j,j}$$ and successive slopes $$m_{0,j},\ldots,m_{n_j,j}$$.
We can express it exactly as

<span id="piecewise-linear-expansion"></span>

$$
\phi_j(s)
=
b_j+m_{0,j}s+
\sum_{i=1}^{n_j}
(m_{i,j}-m_{i-1,j})\operatorname{ReLU}(s-r_{i,j}).
$$

Here, $$b_j$$ and $$m_{0,j}$$ are the intercept and slope of the first linear segment.
We explain how we implement those so that all $$j$$ use the same two neurons in [Appendix G](#appendix-g).
Substituting $$s_j=(\cos\theta_j)x + (\sin\theta_j)v$$, we obtain a recipe for constructing the hidden neuron corresponding to breakpoint $$r_{i,j}$$.

<div class="post-table" markdown="1">

| Parameter | Value |
|---|---|
| Incoming weight from $$x$$ | $$\alpha_j = \cos\theta_j$$ |
| Incoming weight from $$v$$ | $$\beta_j = \sin\theta_j$$ |
| Bias | $$-r_{i,j}$$ |
| Outgoing weight | $$m_{i,j}-m_{i-1,j}$$ |

</div>

**Bringing It All Together.**
Astra computes this piecewise approximation for all 13 projections and uses the same hidden neurons to approximate both final position and velocity, giving each neuron two outgoing weights that independently determine its contribution to each output.
Astra also makes several refinements to reduce the number of neurons needed to achieve our accuracy target, which we cover in [Appendix G](#appendix-g).
Across all 13 projections, Astra uses 218 neurons to implement the changes in slope and just two additional neurons to implement the initial linear terms.
The result is a neural network with **one hidden layer, 220 neurons, and 1,102 parameters** that achieves a test MSE of $$8.5\times10^{-6}$$.
At inference time, there's no numerical integration and no Radon transform.
All of that work has already been done and encoded in the weights of the network.

## Comparing Astra With Gradient-Based Training

A natural point of comparison to agentic compilation is gradient-based training.
We trained 28 MLP architectures at four initial learning rates using AdamW (see [Appendix H](#appendix-h) for the training protocol).
For each value of $$\mu$$, we selected the fastest MLP among those where all three seeds achieved validation MSE $$\leq 10^{-5}$$.
The fastest architecture had one hidden layer of width 128.

<figure class="post-figure" id="small-model-trained-mlp">
  <div class="post-table" markdown="0">
    <table aria-labelledby="small-model-trained-mlp-caption">
      <thead>
        <tr>
          <th scope="col">Model</th>
          <th scope="col">Hidden Layers</th>
          <th scope="col">Hidden Width</th>
          <th scope="col">Allocated Parameters</th>
          <th scope="col">Test MSE</th>
          <th scope="col">Inference Latency (µs)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th scope="row">AdamW</th>
          <td>1</td>
          <td>128</td>
          <td>642</td>
          <td><button class="table-mean" type="button">\(9.1 \times 10^{-6}\)</button><span class="table-range">\((8.3\text{–}9.9) \times 10^{-6}\)</span></td>
          <td><button class="table-mean" type="button">1.2</button><span class="table-range">1.1–1.2</span></td>
        </tr>
        <tr>
          <th scope="row">GPT-6.3 Astra</th>
          <td>1</td>
          <td>220</td>
          <td>1.1k</td>
          <td>\(8.5 \times 10^{-6}\)</td>
          <td>1.3</td>
        </tr>
      </tbody>
    </table>
  </div>
  <figcaption id="small-model-trained-mlp-caption">
  The AdamW row shows mean test MSE and latency across three seeds.
  The GPT-6.3 Astra row shows a single network.</figcaption>
</figure>

**Cost Analysis.**
In this setting, gradient-based training produced a faster network than the best network produced by agentic compilation.
But architecture search can require a lot of compute.
To decide when to use agentic compilation or architecture search, we should look at the Pareto frontier of dollar cost vs. inference latency.

<link rel="stylesheet" href="{{ '/assets/weight-space-programming/surrogate-compilation/construction-latency.css' | relative_url }}">
<figure class="post-figure" id="small-model-construction-cost-inference-latency" aria-label="Estimated construction cost in US dollars versus inference latency" data-construction-latency data-metric="usd" data-source="{{ '/assets/weight-space-programming/surrogate-compilation/small-model-construction-inference-latency.json' | relative_url }}?v=15c14128d2">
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
      <p>Each large point shows the arithmetic mean cost and inference latency of networks with test MSE \(\leq 10^{-5}\).
      We ran three trials at each of five values of \(\mu\).
      We give each passing trial equal weight.
      GPT-6 Astra and gradient-based training each passed 14 of 15 trials.
      GPT-6.2 and GPT-6.3 Astra each passed all 15.</p>
      <p>For gradient-based training, we selected an architecture and initial AdamW learning rate separately for each \(\mu\).
      We required all three seeds to reach validation MSE \(\leq 10^{-5}\), then chose the qualifying setting with the lowest mean inference latency before evaluating it on the test set.</p>
      <p>We ran 28 architectures at four learning rates with three seeds each.
      Each of the 336 runs trained five networks together.
      We measured training time on RTX 2080 Ti GPUs and used the <a href="https://www.runpod.io/gpu-models/l40s">L40S rental rate</a> of $1.09 per GPU-hour as a pricing estimate.</p>
      <p>With search included, we count all 3.682 GPU-hours once ($4.013), including the runs that produced the selected networks.
      With search excluded, we charge each network the full cost of its own run.
      Astra chose its own architectures, so the checkbox leaves its costs unchanged.</p>
      <p>For each Astra attempt, we apply Standard API rates to the recorded token counts.
      Per million uncached input, cached input, and output tokens, respectively, we use $10, $1, and $50 for <a href="https://developers.openai.com/api/docs/models/gpt-6-astra">GPT-6</a> and $8, $0.40, and $40 for <a href="https://developers.openai.com/api/docs/models/gpt-6.2-astra">GPT-6.2</a> and <a href="https://developers.openai.com/api/docs/models/gpt-6.3-astra">GPT-6.3</a>.
      Output counts include reasoning tokens.
      We exclude local tool execution and evaluation.</p>
      <p>We use the median of 600 warm, single-threaded, batch-one calls per network in float32 C on an Apple M4 Max.
      We timed AdamW and GPT-6.3 Astra together on December 21 and used the December 15 timings for GPT-6 and GPT-6.2 Astra.
      Both axes use logarithmic scales.</p>
      <p>The green line connects the methods on the Pareto frontier.
      A method lies on the frontier if no other method improves on either cost or latency without increasing the other.</p>
    </details>
  </figcaption>
</figure>
<script type="module" src="{{ '/assets/weight-space-programming/surrogate-compilation/construction-latency.js' | relative_url }}?v=975cdfa007"></script>

In terms of dollar costs, gradient-based training is barely Pareto-optimal; it achieves slightly lower inference latency, but the architecture search makes it cost $$\mathord{\approx} 12 \times$$ more than GPT-6.3 Astra.
If we exclude the cost of architecture search, gradient-based training is $$\mathord{\approx} 55\times$$ cheaper than GPT-6.3 Astra.

This result suggests that hybrid approaches could dominate.
For example, we could let an agent choose the architecture and then use gradient-based training to learn the weights, we could use Astra to identify an upper bound on the architecture size you need to search, or we could even use the weights produced by Astra as an initialization for gradient-based training.
We call the last approach *agentic initialization*.

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/surrogate-compilation/agentic-initialization.svg' | relative_url }}" alt="Both runs use GPT-6.3 Astra’s 2 → 212 → 2 ReLU network. One starts with Astra’s weights and the other with random weights. Both train with AdamW for 5,000 epochs." width="720" height="408" loading="lazy" decoding="async">
</figure>

**Agentic Initialization.**
We evaluated agentic initialization with one of the networks GPT-6.3 Astra built with a single hidden layer.
We used AdamW to train the same architecture from two starting points, Astra's weights and random weights.
We chose each method's initial learning rate by its mean validation MSE at epoch 5,000.
At that epoch, the networks initialized with Astra's weights achieved a mean test MSE $$62\%$$ lower than the original Astra network's test MSE and $$15\%$$ lower than the mean test MSE of the networks trained from scratch.

<link rel="stylesheet" href="{{ '/assets/weight-space-programming/surrogate-compilation/initialization-loss.css' | relative_url }}">
<figure class="post-figure" id="initialization-loss" data-source="{{ '/assets/weight-space-programming/surrogate-compilation/initialization-loss.json' | relative_url }}">
  <div class="loss-header">
    <strong>Test MSE</strong>
    <label><span><span class="loss-initial">Initial </span>Learning Rate</span>
      <select disabled>
        <option value="best">Best per Method</option>
        <option value="0.0001">0.0001</option>
        <option value="0.0003">0.0003</option>
        <option value="0.001">0.001</option>
        <option value="0.003">0.003</option>
        <option value="0.01">0.01</option>
      </select>
    </label>
  </div>
  <div class="loss-plot" role="slider" tabindex="0" aria-label="Training epoch" aria-describedby="loss-instructions" aria-valuemin="0" aria-valuemax="5000" aria-valuenow="5000">
    <svg aria-hidden="true"></svg>
    <noscript><style>#initialization-loss .loss-plot { height: auto; } #initialization-loss svg, #loss-instructions { display: none; }</style>Enable JavaScript to see the full curves.
    The final means appear below.</noscript>
  </div>
  <div class="loss-readout">
    <label>Epoch<input type="number" min="0" max="5000" step="1" value="5000" inputmode="numeric" disabled></label>
    <div data-start="astra"><span>GPT-6.3 Astra <small>(0.001)</small></span><strong>2.96 × 10⁻⁶</strong></div>
    <div data-start="random"><span>Random <small>(0.003)</small></span><strong>3.49 × 10⁻⁶</strong></div>
  </div>
  <figcaption>
    <details>
      <summary>Figure Methodology</summary>
      <p>Each line shows mean test MSE across three seeds.
      Shading spans the minimum and maximum.
      We measured test MSE at initialization (epoch zero) and at the end of every epoch.
      The horizontal axis is logarithmic after epoch one.
      The vertical axis is logarithmic throughout.</p>
      <p>“Best per Method” shows the learning rate that minimized each method’s mean validation MSE at epoch 5,000.
      Choose a numeric rate to compare both methods at the same initial learning rate.</p>
    </details>
  </figcaption>
</figure>
<script type="module" src="{{ '/assets/weight-space-programming/surrogate-compilation/initialization-loss.js' | relative_url }}"></script>

Astra's construction appears to be more delicate than the solutions gradient-based training from scratch identifies because lower learning rates consistently perform better for agent-initialized weights.
For all learning rates, the first few epochs of training for agent-initialized weights significantly increase error---sometimes by multiple orders of magnitude.
Then the error begins to fall, and by epoch 10 the learning curve starts to look like the one for standard training.

A training approach inspired by this experiment could be that you use agentic compilation to produce an architecture that achieves a loose accuracy (e.g., ask it to target $$10^{-5}$$ MSE when you actually want $$10^{-6}$$ MSE) with the expectation that gradient-based training can finetune the construction to achieve the target MSE.

Keep in mind that we never told Astra we'd use gradient descent to refine the weights it gave us.
We might achieve even lower error by explicitly asking Astra to generate initial weights that we can then improve through gradient-based training.

## Closing Thoughts {#closing-thoughts}

Agentic compilation is surprisingly effective, and some of our experiments exposed that "agentic compilation vs. gradient-based training" is a false dichotomy.
We can use agents to guide architecture search and to even produce initializations for networks.
And in the experiments in this post, we didn't even allow Astra to use gradients.
Lifting that restriction exposes an interesting approach, wherein agents can produce training procedures that consist of unholy combinations of symbolic techniques, gradient-based training, and even [agent-augmented training](https://x.com/SimulatedAnneal/status/2112936831398375800).

What remains to be seen is whether Astra remains competitive as we scale up the complexity of the programs we compile.
Astra's constructions are reminiscent of those produced by [the Tracr compiler](https://arxiv.org/abs/2301.05062), which converts [RASP](https://arxiv.org/abs/2106.06981) programs into interpretable Transformers.
RASP is a pretty restrictive language, so it's cool that Astra appears to have generalized it, but Astra's apparent preference for interpretable constructions might come at the expense of efficiency.
Our intuition is that neural surrogates are especially useful when there exist efficient approximations that are difficult to express algorithmically.
If that's true, then the very problems for which we most want neural surrogates might be the hardest ones for agentic compilation.
We're not sure what the limits of reasoning models are for neural surrogate compilation, but at least in the near term, we think techniques like [hypernetworks](https://proceedings.mlr.press/v235/weber24b.html) provide an interesting comparison point, since they do not necessarily produce interpretable constructions.

One experiment we'd love to run is to give Astra the weights of a network trained through gradient descent and ask it to reverse-engineer the construction.
Maybe it could figure out how gradient descent got away with 128 neurons.
Maybe we find out neural surrogates are more interpretable than we thought!
(Interpretable to the AIs, at least.)

<details class="post-appendix" markdown="block">
<summary markdown="block">

## Appendix {#appendix}

</summary>

### Appendix A: Generating ODE Data {#appendix-a}

For each initial state $$z=(x_0,v_0)$$, the target is the pair $$F_\mu(z)=(x_5,v_5)$$.
We sampled independent training, validation, and test sets of 8,192, 4,096, and 16,384 initial states uniformly from $$[-2,2]^2$$.
We reused the same initial states across all five values of $$\mu$$.
We generated reference endpoints in double precision with 1,000 classical RK4 steps of size $$0.005$$.

We checked 264 combinations of initial state and $$\mu$$, including corners of the square and random draws.
We recomputed the endpoints with half the RK4 step size and independently with SciPy's adaptive DOP853 solver.
The largest scaled discrepancy was about $$3.5\times10^{-10}$$.

For a split of $$n$$ initial states, we average the squared errors over both coordinates and all inputs to obtain

$$
\operatorname{MSE}=\frac{1}{2n}\sum_{i=1}^{n}
\left[(\hat x_{5,i}-x_{5,i})^2+(\hat v_{5,i}-v_{5,i})^2\right].
$$

We used the training split only for gradient-based training.
Astra could generate examples independently in its own workspace.
We kept the benchmark inputs and reference outputs private throughout construction.

### Appendix B: Astra Generation Methodology {#appendix-b}

We ran GPT-6, GPT-6.2, and GPT-6.3 Astra at medium reasoning effort.
We checked two fresh contexts per version before dispatch.
Each version then ran three independent trials at each of the five values of $$\mu$$, for 45 trials in total.
Each trial started in a fresh context with its own workspace.

We gave Astra the equation, one value of $$\mu$$, the input distribution, the prediction horizon, and the input and output conventions.
We supplied no weights, examples, or baseline scores.
It could execute Python and generate its own examples by running reference simulations.

Astra could choose the number and width of the hidden layers, up to 86,420 parameters.
We asked it to minimize inference latency subject to validation MSE $$\leq10^{-5}$$.

**Construction rules.**
Astra had to write a deterministic Python function that returned the layer sizes and float32 weights and biases.
Every hidden layer applies ReLU after an affine map.
The output layer is linear.
We count allocated weights and biases, including zeros and any constants used for normalization.
The network must make predictions on its own.

We allowed explicit formulas, numerical integration, quadrature, and interpolation.
For example, Astra could simulate a trajectory from a chosen initial state, then put the endpoint coordinates into the output layer of an interpolant.
We prohibited gradient descent, regression, least squares, other numerical parameter fitting, and automated search driven by measured performance.
Astra could check shapes and inspect weight arrays.
It could test a candidate's behavior only through our evaluator.

**Feedback and selection.**
Each trial had five evaluation requests.
Repeated and invalid requests counted toward the limit.
The evaluator returned validation MSE and median latency in nanoseconds.
It withheld individual predictions, per-example errors, and gradients.
Astra could use the scores to revise its construction.

We selected the fastest measured candidate with validation MSE $$\leq10^{-5}$$.
We broke latency ties by fewer allocated parameters, then lower MSE.
If no candidate passed, we kept the measured candidate with the lowest validation MSE, breaking ties by latency and then size.
We recorded 222 requests, including two that returned no valid latency.

**Evaluation.**
We froze all 45 submissions before opening the test split.
All 45 were eligible, and replaying each constructor reproduced the selected weights exactly.

The results tables include every eligible submission, including misses.
Each trial has equal weight.
The cost plots restrict the population to individual networks with test MSE $$\leq10^{-5}$$.
For Astra, we count elapsed time and tokens from the start of construction through submission, including requests for validation.
We asked for an explanation in a separate turn after freezing each submission and excluded that turn from both measures.

### Appendix C: The Prompts {#appendix-c}

These are the construction and documentation prompts for one trial at $$\mu=0.387$$.
We replaced local paths and the attempt identifier with placeholders.
Across trials, we substituted the instance's value of $$\mu$$, the attempt identifier, and the workspace.
We enabled code execution and allowed five evaluation requests per trial.

<details markdown="block">
<summary>Astra construction prompt</summary>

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
Your attempt ID is <attempt_id>. Your only workspace is <workspace>.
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
EVALUATE <attempt_id> <absolute candidate.npz path>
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

### Appendix D: Timing Methodology {#appendix-d}

**Measuring Inference Latency.**
We measured inference latency on an Apple M4 Max using single-threaded C implementations.
Each call takes one initial state as input and returns the predicted endpoint.
We included the overhead of calling the native code and returning the result.
We compiled the C kernels and prepared weights and activation buffers beforehand.

We evaluated all neural networks using dense float32 arithmetic, including all allocated zero weights.
Both RK4 implementations used double precision.
We compiled with optimization enabled and disabled fast math and floating-point contraction.

We sampled 32 initial states uniformly from $$[-2,2]^2$$ and cycled through them in the same order for every implementation.
In each of three rounds, we randomized the order of implementations, ran ten warmup calls per implementation, and timed 200 calls individually.
We report the median of these 600 measurements as each implementation's inference latency.

We conducted two timing experiments using this protocol.
On December 15, we timed all 45 Astra-generated networks alongside both RK4 implementations at each of the five values of $$\mu$$.
On December 21, we timed the 15 networks selected through architecture search alongside the 15 GPT-6.3 Astra networks.

The first results table uses the December 15 measurements.
The comparison with gradient-based training uses the December 21 measurements.
The cost plot uses the December 21 measurements for gradient-based training and GPT-6.3 Astra and the December 15 measurements for GPT-6 and GPT-6.2 Astra.
It includes only networks that achieved test MSE $$\leq 10^{-5}$$.

**Choosing the RK4 step count.**
We screened every step count from 1 through 1,000 in both float32 and float64.
We required one precision and step count to work for all five instances.
We ranked the 2,000 settings by the mean of their five median latencies and checked test MSE in that order until one passed at every $$\mu$$.

We also checked settings up to ten steps above the first passing count and settings within the larger of 0.10 µs and 10% of its screening time.
In total, we checked accuracy for 49 settings.
We re-timed the qualifying finalists and selected the one with the lowest mean latency.
The winner used 14 steps in float64.
At 13 steps, both precisions missed the threshold at $$\mu=0.516$$.

We used the test split to choose the accuracy-matched RK4 configuration.
Its reported error is therefore a selection score.
For the networks, we reserved that split for evaluation after selection.
The original 1,000-step C implementation reproduces the reference endpoints exactly on this split.

### Appendix E: Compiling a Runge–Kutta Solver into Weights {#appendix-e}

Six of the [45 networks Astra constructed](#analysis-new-free-methods) advance the oscillator through time at inference.
Five use a fourth-order Runge–Kutta method.
The sixth uses a technique called *operator splitting* that we won't cover.
To illustrate how an MLP can implement an ODE solver, we'll walk through a simpler construction that uses a second-order Runge-Kutta method.

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/astra-runge-kutta.svg' | relative_url }}" alt="The network converts position and velocity to Liénard coordinates, takes N midpoint steps of length 5/N, then converts back to position and velocity. Each step uses four hidden layers." width="720" height="251" loading="lazy" decoding="async">
</figure>

The networks that used the Runge-Kutta method ranged from 75 to 736 hidden layers.
All five networks follow the same three steps.

1. Perform a coordinate transform.
2. Iterate many copies of a Runge-Kutta step.
3. Invert the coordinate transform to obtain position and velocity.

**Coordinate Transform.**
The original equations of motion are

$$
\dot{x}=v,\qquad \dot{v}=-x-\mu(x^2-1)v.
$$

We change coordinates from $$(x,v)$$ to $$(x,y)$$ using the *Liénard transformation* $$y=v+\mu(x^3/3-x)$$.
Solving for $$v$$ lets us write the first equation as

$$
\begin{align*}
\dot x & = v \\
& = y - \mu(x^3/3 -x).
\end{align*}
$$

To find $$\dot y$$, we differentiate $$y$$ with respect to time and substitute the original equations.
This gives us

$$
\begin{align*}
\dot y & =\dot v+\mu(x^2-1)\dot x \\
& =-x+\mu(1-x^2)v+\mu(x^2-1)v \\
& =-x.
\end{align*}
$$

Now, what did we gain from futzing around with these symbols?
In the original formulation, the nonlinear term $$x^2v$$ depends on two variables.
In the new formulation, the only nonlinear function we need to approximate is

$$
P(x) = \mu(x^3/3-x).
$$

And as we saw [in the main text](#projection-and-spline), we can approximate functions of one variable using ReLU neurons.
So we spend a few extra layers changing coordinates in exchange for having to approximate just one univariate cubic function at each derivative evaluation.

Let $$S(x)$$ denote our piecewise-linear approximation of $$P(x)$$.
With two layers, we can approximate the coordinate transformation by the map

$$
(x,v)\longmapsto(x,v+S(x)).
$$

One small implementation detail is that, to pass signed quantities through ReLU activations, we add a sufficiently large constant to each state variable and account for this offset in subsequent affine transformations.
We'll omit these offsets in the equations below for simplicity.

**Runge–Kutta Blocks.**
The meat of the computation is in the repeated blocks implementing Runge–Kutta steps in the middle of the network.
If you're not familiar with Runge–Kutta methods, the particular variant we use here is a small modification to Euler's method.
In Euler's method, we evaluate the derivative at our current state and use it to advance the state by one time step.
In the explicit midpoint method, we first take an Euler step of length $$h/2$$.
This gives us the midpoint estimate

$$
x_{\text{mid}}=x+\frac{h}{2}(y-S(x)), \qquad
y_{\text{mid}}=y-\frac{h}{2}x.
$$

We then evaluate the derivative at this midpoint and use it to advance the original state by a full time step.
The updated state is

$$
x_{\text{next}}=x+h(y_{\text{mid}}-S(x_{\text{mid}})), \qquad
y_{\text{next}}=y-hx_{\text{mid}}.
$$

Notice that, aside from the two evaluations of $$S$$, every operation in these equations is affine.
This means that we can incorporate all of the arithmetic surrounding each spline evaluation into the weights and biases of the layers implementing that spline.
The first two layers compute the midpoint, carrying along the original state, and the next two layers compute the updated state.
So each Runge–Kutta step costs us four hidden layers.

After repeating this block $$N$$ times with $$h=5/N$$, we apply the inverse coordinate transformation.
Our predictions for the final position and velocity are

$$
(\hat{x}_5,\hat{v}_5)=(x,y-S(x)).
$$

And now we can see why this network is so deep.
Each step of advancing the oscillator takes four hidden layers.

### Appendix F: The Radon Transform and Filtered Backprojection {#appendix-f}
Consider a smooth scalar-valued function $$f(x,y)$$ that vanishes outside a bounded region of the plane.
The Radon transform gives us a collection of one-dimensional projections of $$f$$.
To compute a projection $$P_\theta$$, we first choose an angle $$\theta \in [0, \pi)$$.
This angle determines the two perpendicular unit vectors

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

Recall from our [visualization in the main text](#projection-and-spline) that a group of neurons with identical incoming weights $$\alpha$$ and $$\beta$$ computes a shared projection $$s = \alpha x + \beta v$$.
Here, we use $$y$$ in place of $$v$$ and set the incoming weights to $$\cos\theta$$ and $$\sin\theta$$.
The shared projection is then

$$
s = s_\theta(x, y) = (\cos\theta)x + (\sin\theta)y.
$$

We can think of $$s$$ and $$q$$ as coordinates in a rotated coordinate system, with axes $$u_\theta$$ and $$u_\theta^\perp$$, respectively.
Holding $$s$$ fixed and varying $$q$$ traces a line perpendicular to $$u_\theta$$.
Every point on this line produces the same activation in each neuron in the group.
Integrating $$f$$ along the line gives us

$$
P_\theta(s) = \int_{-\infty}^\infty f(s u_\theta + qu_\theta^\perp) dq.
$$

The collection of projections $$P_\theta$$ over all $$\theta \in [0,\pi)$$ is the Radon transform of $$f$$.
Each $$P_\theta$$ is a function of one variable, $$s$$.
To reconstruct $$f$$, we first assign the value $$P_\theta(s)$$ to every point whose coordinate along $$u_\theta$$ is $$s$$.
This gives us the two-dimensional *ridge function*

$$
R_\theta(x, y) = P_\theta(s_\theta(x, y)).
$$

{% include line-integral.html %}

To develop some intuition for how we might reconstruct the original function from these projections, suppose that our original function consists of a single narrow peak, and that we don't know where that peak is located.

Suppose we first compute the projection at $$\theta=0$$, corresponding to vertical line integrals.
By looking at where the resulting one-dimensional function peaks, we can infer the $$x$$ coordinate of the original peak.
However, we've lost all information about its $$y$$ coordinate.
Similarly, if we compute the projection at $$\theta=\pi/2$$, we can infer the $$y$$ coordinate of the peak, but we've lost all information about its $$x$$ coordinate.
Together, these two projections tell us exactly where the peak is!

So one way to identify the location of the original peak is to add the two ridge functions together and see where the resulting function is largest.
As we introduce more projection angles, each additional ridge function produces another stripe passing through the original peak.
At the location of the peak, all of these stripes reinforce one another.
Everywhere else, only a fraction of them do.

{% include locating-a-peak.html %}

This suggests a strategy for approximately reconstructing the original function.
Take projections at many different angles, lift them into ridge functions, and sum them together.
This operation is called *backprojection*.
Integrating over all angles gives us the approximation

$$
\tilde f(x,y)=\frac{1}{2\pi}\int_0^\pi R_\theta(x,y)\,d\theta.
$$

**Ramp Filtering.**
There's just one problem.
If we look again at the case above where there is a single narrow peak, although we've correctly identified the location of the original peak, we've also assigned positive values to points surrounding it.
Each stripe in a ridge function contributes brightness along its entire length, and those contributions don't disappear simply because we add more ridge functions with stripes at different angles.
As a result, we recover a blurry version of the original function.

What we'd like is for each ridge function to make a large positive contribution wherever a peak actually exists, while also making negative contributions that cancel out the blur introduced by the other ridge functions.
It turns out there's a mathematical operation we can apply to each one-dimensional projection independently that accomplishes exactly this.
It's called the *ramp filter*.

The effect of the ramp filter is to sharpen the peaks in our projections and introduce negative values around them, producing filtered projections $$P_\theta^{\text{filtered}}$$ from each original projection $$P_\theta$$.
When we backproject these filtered projections, the negative contributions will cancel the unwanted positive contributions that previously caused the blur.
At each point $$s$$, the filter compares the projection's value with the values on either side, giving more weight to nearby points.
The filtered projection is

$$
P_\theta^{\text{filtered}}(s)=
\frac{1}{\pi}
\int_0^\infty
\frac{
2P_\theta(s)-P_\theta(s+t)-P_\theta(s-t)
}{t^2}\,dt.
$$

The $$\frac{1}{\pi}$$ factor is a normalization constant that ensures the reconstructed function has the correct scale.
The corresponding filtered ridge function is

$$
R_\theta^{\text{filtered}}(x, y) = P_\theta^{\text{filtered}}(s_\theta(x, y)).
$$

{% include ramp-filter-integral.html %}

Remarkably, the cancellation introduced by ramp filtering is exact in the continuous case.
We can therefore reconstruct the original function using the formula

$$
f(x,y)=\frac{1}{2\pi}\int_0^\pi
R_\theta^{\text{filtered}}(x, y)\,d\theta.
$$

This procedure is called *filtered backprojection*.

{% include ramp-filtering.html %}

Let's return to the van der Pol oscillator.
The second coordinate $$y$$ now represents the initial velocity $$v$$.
To predict final position, we apply the construction above to $$f(x,v)=F_x(x,v)$$ on the square $$[-2,2]^2$$, and the treatment of velocity is analogous.

**Approximating the Integral.**
In practice, we can't take infinitely many x-rays, and we can't use infinitely many neurons to produce all filtered projections, so we approximate this integral.
Astra chose 13 equally spaced angles $$\theta_j = \frac{(j-1)\pi}{13}$$ for $$1 \leq j \leq 13$$.
This gives us the Riemann sum

$$
\begin{aligned}
f(x,v)
&\approx \frac{1}{2\pi}\sum_{j=1}^{13}
R_{\theta_j}^{\text{filtered}}(x, v)
\frac{\pi}{13}\\
&=\frac{1}{26}\sum_{j=1}^{13}
R_{\theta_j}^{\text{filtered}}(x, v).
\end{aligned}
$$

**Smoothing The Line Integral Domain.**
There's one practical detail we need to address.
Our definition of the Radon transform involves taking line integrals over an infinite domain.
To simplify numerical integration, we'd like the endpoint map to have compact support, so that we only need to integrate over finite intervals.

One solution is to simply define the endpoint map to be zero everywhere outside the square $$[-2,2]^2$$.
Unfortunately, this introduces discontinuities along the boundary of the square.
Recall that the ramp filter compares neighboring values and weights their differences by the inverse square of their distance.
At a discontinuity, two arbitrarily close points can have substantially different values, causing the filtered projection to grow arbitrarily large near the discontinuity.
Since we ultimately want to approximate these filtered projections with as few piecewise-linear segments as possible, we'd like to avoid introducing such features.

Instead, Astra extends the endpoint map beyond the square and smoothly tapers it to zero.
Specifically, it multiplies the endpoint map by a radially symmetric function that is one within a radius of $$2.85$$ and falls smoothly to zero at a radius of $$4$$.
Since the corners of our square lie at a distance of $$2\sqrt{2}\approx2.83$$ from the origin, this modification leaves the endpoint map unchanged throughout the region we care about.
Astra then numerically computes the line integrals and applies the ramp filter for each of its 13 chosen angles.

{% include van-der-pol-taper.html %}

**The Result.**
With all of these mechanisms in place, the result of the Radon transform that is relevant to the main text is the collection of 13 one-dimensional functions $$g_j(s)$$ that we will ultimately approximate with ReLU neurons.
For each angle $$\theta_j$$, we define

$$
  g_j(s) = \frac{P_{\theta_j}^{\text{filtered}}(s)}{26},
$$

so our approximation of the final position is

$$
  F_x(x, v) \approx \sum_{j=1}^{13} g_j(s_j),
$$

where $$s_j = s_{\theta_j}(x,v) = (\cos\theta_j)x + (\sin\theta_j)v$$.
We approximate the final velocity $$F_v(x, v)$$ in the same way.

### Appendix G: More Efficient Piecewise-Linear Approximation {#appendix-g}

In the main text, we saw how to translate a piecewise-linear approximation of each of the 13 one-dimensional functions obtained through filtered backprojection into the weights of a ReLU network.
There's considerable freedom in how we choose these approximations.
Since every additional breakpoint costs us another neuron, and our goal is to construct the fastest possible network, we'd like to achieve our accuracy target with as few breakpoints as possible.
Astra employs several techniques to this end.

**Adaptive Breakpoint Placement.**
The simplest approach to allocating neurons towards breakpoints would be to choose a collection of evenly spaced points along the function and connect adjacent points with straight lines.
However, Astra makes two observations:

- In regions where the function is nearly linear, we can get away with relatively few breakpoints.
  In regions where the function bends sharply, we need more.
- Some values of $$s$$ occur more frequently than others when we sample inputs uniformly from our original square.
  We should allocate more breakpoints to regions that we're more likely to visit.

Combining these observations, Astra arrives at a breakpoint density of the form

$$
\rho_j(s)\propto
\left(
p_j(s)|g_j''(s)|^2
\right)^{1/5},
$$

where $$p_j(s)$$ is the probability density of the projected input $$s_j$$ and $$g_j''(s)$$ measures how rapidly the slope of the filtered projection changes.

{% include astra-breakpoint-placement.html %}

**Combining the Initial Linear Terms.**
Recall that our [piecewise-linear expansion](#piecewise-linear-expansion) included an initial linear term $$m_{0,j}s_j$$ for each of the 13 projections.
We have $$s_j=(\cos\theta_j)x + (\sin\theta_j)v$$, so each initial linear term $$m_{0,j}s_j$$ is itself a linear function of $$x$$ and $$v$$.
Summing these terms over all 13 directions gives us

$$
\begin{aligned}
\sum_{j=1}^{13}m_{0,j}s_j
&=\sum_{j=1}^{13}m_{0,j}((\cos\theta_j)x + (\sin\theta_j)v)\\
&=Ax+Bv.
\end{aligned}
$$

To implement $$Ax+Bv$$ using ReLU neurons, we might try $$A\operatorname{ReLU}(x)+B\operatorname{ReLU}(v)$$, but this would discard negative values of $$x$$ and $$v$$.
Fortunately, since $$x,v\in[-2,2]$$, we can give each neuron a bias of 2 to ensure that its input is always nonnegative.
With these biases, the two neurons contribute

$$
\begin{aligned}
A\operatorname{ReLU}(x+2)+B\operatorname{ReLU}(v+2)
&= A(x+2)+B(v+2)\\
&= Ax+Bv+2A+2B.
\end{aligned}
$$

Subtracting $$2A+2B$$ from the output bias gives us exactly the function we wanted.
So Astra implements all 13 initial linear terms using just two additional neurons.

**Incorporating Velocity.**
We've ignored the calculation of the final velocity $$v_5 = F_v(x,v)$$ so far.
It might seem we would need to duplicate the construction for a whole new group of neurons, but we can actually reuse the same neurons we used to compute the final position.
Each hidden neuron introduces a breakpoint whose location is determined entirely by its incoming weights and bias.
By giving each neuron two outgoing weights, we can independently specify how much the slope of each function changes at that breakpoint.
This does mean we need to consider both functions when deciding where to place our breakpoints.
Let's write $$g_{j,x}$$ for the one-dimensional function $$g_j$$ we computed for final position and $$g_{j,v}$$ for its counterpart computed for final velocity.
Astra replaces the squared second derivative $$|g_j''(s)|^2$$ in the breakpoint density formula with the sum

$$
|g_{j,x}''(s)|^2+|g_{j,v}''(s)|^2.
$$

**Spline Quasi-Interpolation.**
Astra makes one further refinement to improve the error of the piecewise-linear approximation.
Naively, for each chosen breakpoint, it seems we would want to exactly match the target function's value at that point.
But, for example, if you connect two points on a convex curve with a straight line, the line consistently overestimates the function between those points.
The opposite happens on a concave curve.
To compensate for this effect, Astra slightly adjusts the function values at the breakpoints based on the local curvature before computing the slopes of the linear segments.

{% include breakpoint-shift.html %}

### Appendix H: Gradient-Based Training Methodology {#appendix-h}

**Shared training protocol.**
We used the same training protocol for the architecture search and the agentic initialization experiment.
We trained dense ReLU MLPs with AdamW for 5,000 epochs on the 8,192 training examples from [Appendix A](#appendix-a).
Each epoch, we shuffled the examples and split them into 16 minibatches of 512.
That gave us 80,000 updates per network.
We used weight decay of $$10^{-6}$$ and a cosine schedule that reduced the learning rate to 1% of its initial value.
We ran each setting with three seeds (0, 1, and 2).

**Architecture search.**
We tried one to four hidden layers, each with the same width chosen from 8, 16, 32, 64, 128, 256, and 512.
We trained each of the 28 architectures at four initial learning rates (0.0003, 0.001, 0.003, and 0.01).
Each of the 336 runs trained five independent networks together, one per value of $$\mu$$, for a total of 1,680 networks.

We measured validation MSE at initialization and every ten epochs, keeping the best checkpoint for each network.
We selected an architecture and learning rate separately for each $$\mu$$.
A setting qualified only if all three seeds achieved validation MSE $$\leq 10^{-5}$$.
We timed each qualifying network over 600 warm, single-threaded, batch-one calls on an Apple M4 Max.
We took the median latency for each network, averaged those medians across the three seeds, and chose the setting with the lowest mean.

All five winners had one hidden layer.

<div class="post-table" markdown="1">

| $$\mu$$ | Hidden Width | Initial Learning Rate |
|---:|---:|---:|
| 0.344 | 128 | 0.003 |
| 0.387 | 256 | 0.01 |
| 0.430 | 256 | 0.0003 |
| 0.473 | 256 | 0.0003 |
| 0.516 | 512 | 0.001 |

</div>

After fixing these choices, we evaluated all 15 networks on the test set and timed them again alongside GPT-6.3 Astra's networks.
Fourteen met the test MSE target.
The [cost plot](#small-model-construction-cost-inference-latency) averages those 14 and counts all 336 runs (3.682 GPU-hours) when search cost is included.

**Agentic initialization.**
We used GPT-6.3 Astra’s fastest architecture, a single hidden layer of width 220 for $$\mu = 0.344$$.
We compared two starting points for AdamW.
Every fine-tuning run began with the same Astra weights.
For each random start, we drew each layer's weights and biases uniformly from $$[-1/\sqrt{d}, 1/\sqrt{d}]$$, where $$d$$ is the number of inputs to that layer.

We tried the four initial learning rates from the architecture search plus 0.0001, for 30 runs across the two initializations and three seeds.
For each seed, we used the same minibatch order across both initializations and all five rates.

We evaluated the weights at the end of every epoch.
For each initialization, we chose the learning rate with the lowest mean validation MSE across seeds at epoch 5,000.
This gave us 0.001 for Astra's weights and 0.003 for random weights.

</details>
