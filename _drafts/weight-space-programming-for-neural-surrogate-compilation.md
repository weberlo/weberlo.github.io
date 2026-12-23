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

We asked Astra to generate neural networks that simulate an ODE without any training and found it was able to complete this task, and it produced faster networks with each subsequent version of Astra.

We analyzed the constructions Astra used and found that the fastest networks exploited the same mathematics as CT scans to implement the target function using a single hidden layer.
In other constructions, Astra compiled ODE solvers into the weights using a number of hidden layers ranging from 51 to 736!

We compared Astra's constructions to those found by gradient-based training and found even the fastest construction produced by Astra was $$1.23\times$$ slower than the fastest network produced by gradient-based training.
<!-- When compared to gradient-based training, the fastest network produced by 6.3 Astra was $$1.23\times$$ slower. -->
However, the architecture search required by gradient-based training costs $$12\times$$ more than 6.3 Astra, suggesting hybrid methods as a promising approach.
We tested a hybrid method where we used the fastest network produced by Astra as an initialization for gradient-based training, and it achieved $$15\%$$ lower error than networks trained from random initialization.
</div>

**Contents**

* Contents
{:toc}

<script src="{{ '/assets/weight-space-programming/appendix.js' | relative_url }}" defer></script>

{% include post-todo.html text="i want to give wsl it's flowers but the current wording ain't it" %}

*[Weight space learning](https://weight-space-learning.github.io/)* is a nascent research area that treats neural network weights as a data modality and recent results have shown that frontier language models are now capable of understanding and even producing weights, an approach called [weight space programming](https://rikiyat.github.io/blog/weight-space-programming/).
 <!-- modern frontier models have shown promising capabilities in reading and writing to read and write
 have shown promise 
Modern frontier models can reason about *[weight space](https://rikiyat.github.io/blog/weight-space-programming/)*---neural network weights viewed as a data modality. -->
<!-- The frontier models can finally [reason about weight space](https://rikiyat.github.io/blog/weight-space-programming/), and these recent improvements have piqued the interest of many. -->
These results looked promising enough that we considered using agent-generated weights as an approach in my research area: *neural surrogate compilation*.

Neural surrogate compilation is the process of converting programs into neural networks that approximate the behavior of those programs.
We call the resulting neural networks *neural surrogates*.
It sounds like a strange idea, but there are practical benefits; the three I always mention are wall-clock speedups, improved simulation accuracy, and gradient-based optimization.
Read [my group's survey paper](https://dl.acm.org/doi/10.1145/3486607.3486748) if you’re interested in how neural surrogates achieve these feats, because for the rest of the post, I’m going to assume you’re on board with the program.

<!-- Training neural surrogates usually means using gradient descent to learn the weights. So we started thinking: can agent-generated weights shortcut this process? -->

Before we begin in full, I want to put up a big disclaimer: **we’re not trying to achieve wall-clock speedups over the program we compile in this post**.  We’re going to look at a small-scale benchmark that serves as a microcosm of the setting where neural surrogates achieve speedups over programs, but the chief goal of this post is to assess the ability and cost-effectiveness of Astra for generating weights, a technique we'll refer to as *agentic compilation*.

## Agentic Compilation {#the-experiment}

We asked GPT-6, GPT-6.2, and GPT-6.3 Astra to construct neural networks that approximate the solution of an ordinary differential equation (ODE).
Our sole benchmark is the [the van der Pol oscillator](https://en.wikipedia.org/wiki/Van_der_Pol_oscillator), which is governed by the following equations:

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
  <figcaption>The arrows show the flow field for the selected value of \(\mu\), which defaults to \(0.430\). The diamond marks the state at \(t = 5\). The dashed box bounds the initial states used in the benchmark.</figcaption>
</figure>
<script type="module" src="{{ '/assets/weight-space-programming/oscillator-plot.js' | relative_url }}"></script>

We generated five instances of the van der Pol oscillator by varying $$\mu$$:

$$\mu\in\{0.344,0.387,0.430,0.473,0.516\}.$$

The interface for the neural networks we construct is that each network takes an initial state $$(x,v)$$ and predicts the state five time units later.
We sampled initial states uniformly from $$[-2,2]^2$$.
More details in [Appendix A](#appendix-a).

<!-- ### Methodology -->
We asked each version of Astra to construct the fastest ReLU MLP it could with validation MSE at most $$10^{-5}$$.
It had to compute the weights directly, without gradient descent, regression, or other numerical fitting, and it could ask us to evaluate up to five candidates per trial.
[Appendix C](#appendix-c) describes the selection rule and [Appendix D](#appendix-d) gives the prompts.

<!-- We ran three trials per value of $$\mu$$ for each Astra version. All 45 trials produced an eligible network. We froze the selections before evaluating them on the test set. GPT-6 met the target on 14 of 15 trials. GPT-6.2 and GPT-6.3 each met it on all 15. The one miss, at $$\mu=0.387$$, had a test MSE of $$4.5\times10^{-4}$$. We include it in the table. -->

We also timed two C implementations of the program that generates the reference answers. The original uses 1,000 steps of fourth-order Runge–Kutta (RK4). Then as a comparison point to the generated surrogates, we constructed an accuracy-matched version that uses the fewest steps while still achieving a test MSE $$\leq 10^{-5}$$ for all five values of $$\mu$$. [Appendix E](#appendix-e) describes the timing protocol and how we selected the step count.

**Results.**
GPT-6 Astra satisfied the accuracy constraint in all but one trial we ran, and GPT-6.2 and GPT-6.3 Astra satisfied the accuracy constraint in all trials we ran!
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
The fastest network was produced by GPT-6.3 Astra.
It used only a single hidden layer with 212 neurons, and it achieved an inference latency of $$1.3\mu$$s.
<!-- Now we're going to figure out how Astra did it. -->
<!-- We said our goal wasn't to achieve speedups over the original program, but it's still natural to ask whether we can do better.
So... -->

{% include post-todo.html text="Need to be consistent about whether it's 212 or 220 neurons." %}

## Analyzing Astra's Fastest Construction {#analysis-new-draft}

We looked through the programs Astra wrote to generate its weights and identified four distinct approaches.
The table below shows how often each version of Astra used each approach across 15 trials.

<!-- {% include post-todo.html text="Note somewhere that Astra has an affinity for approximating one-dimensional functions instead of multivariate functions" %} -->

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
    <strong>D.</strong> To reconstruct the same dome, we integrate along parallel lines at many angles and filter each projection. The network adds the resulting ridges.
  </figcaption>
</figure>

The function we want our neural surrogate to approximate is the *endpoint map*.
For a fixed value of $$\mu$$, the endpoint map $$F: [-2,2]^2 \to \mathbb{R}^2$$ takes an initial state $$(x_0,v_0)$$ and returns the oscillator's state $$F(x_0,v_0)=(x_5,v_5)$$ five time units later.
We'll write $$F_x$$ for the final position and $$F_v$$ for the final velocity.
The [earlier visualization](#shape-of-motion) of the van der Pol oscillator showed the final position and velocity $$F(x, v)$$ for a single initial state $$(x, v)$$, constituting a single value of the endpoint map.
The visualization below shows the final position (left panel) and velocity (right panel) for all initial states, depicting the entire endpoint map.

{% include endpoint-map.html %}

In six of the 45 trials, Astra constructed a network that implements an ODE solver in its weights, advancing the oscillator through time during inference (A).
[Appendix F](#appendix-f) walks through an example of this approach.

In the remaining 39 trials, Astra constructed a network that approximates the endpoint map directly (B–D).
The fastest of these constructions used Radon ridge decomposition (D) and required just one hidden layer.
<!-- What's particularly interesting is how often Astra found a way to reduce the problem of approximating a function of two variables to approximating a collection of functions of one variable.
Both ridge decomposition methods exploit this idea, and together they account for 30 of the 45 constructions.
The two methods differ in how Astra obtains those one-dimensional functions. -->

#### Radon Ridge Decomposition

<!-- Let's start our discussion of 6.3 Astra's approach by considering a naive approach first. -->
Let's start our discussion of 6.3 Astra's approach by considering a naive approach first.
If our goal is to approximate the endpoint map---which varies in both $$x$$ and $$v$$---then why not perform a direct approximation of this multivariate function?

<!-- The core idea behind GPT-6.3 Astra's construction is the same idea that enables CT scans: the [Radon transform](https://en.wikipedia.org/wiki/Radon_transform).
In a CT scan, one recovers a 3D image from many 2D x-rays taken at different angles.
Similarly, Astra decomposes the task of approximating the endpoint map---which varies in both $$x$$ and $$v$$---into the task of approximating many one-dimensional projections of the endpoint map.
Now, why would it do this?
Why not use a more direct approximation of the 2D function? -->

**A Naive Approach.**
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
For simplicity, let's start by looking at how a ReLU MLP with a single hidden layer computes the final position $$x_5=F_x(x,v)$$:

$$
\hat{x}_5 = b + \sum_{i=1}^n c_i \operatorname{ReLU}(a_i x + b_i v + d_i),
$$

where $$n$$ is the number of neurons in the hidden layer.
We can view the expression $$a_i x + b_i v$$ as being a projection $$s = a_i x + b_i v$$ onto a single dimension.
So each hidden neuron is computing a projection, followed by a one-dimensional function $$\operatorname{ReLU}(s + d_i)$$.

Now suppose three neurons have identical incoming weights, so they all compute the projection $$s = ax + bv$$, but they have different biases and outgoing weights.
Together, they compute a one-dimensional piecewise-linear function $$\phi(s)$$ with three breakpoints:

$$
\phi(s) = c_1\operatorname{ReLU}(s+d_1) + c_2\operatorname{ReLU}(s+d_2) + c_3\operatorname{ReLU}(s+d_3).
$$

The bias $$d_i$$ for each neuron determines where each breakpoint is placed and, in the regions where neuron $$i$$ is active, its outgoing weight $$c_i$$ contributes to the slope in that region.

{% include projection-and-spline.html %}

Now imagine we have $$k$$ groups of neurons, each group sharing a different projection $$s_j = a_j x + b_j v$$.
Our network's computation looks like

$$
\hat x_5 = \sum_{j=1}^k \phi_j(s_j)
$$

So Astra reasoned that if it can mathematically decompose the endpoint map into a sum of one-dimensional piecewise-linear functions along different projections, then it immediately knows how to express that decomposition as a neural network.
And because every neuron operates directly on the original input, the entire construction fits into one hidden layer.

**Finding the One-Dimensional Functions.**
It turns out there's a well-established mathematical technique for decomposing a multivariate function into a sum of univariate functions evaluated along different projections. It's the same technique used to reconstruct images from CT scans.
Using a technique called *filtered backprojection*, Astra obtains an approximation offline of the form

$$F_x(x,v)\approx\sum_{j=1}^{13}g_j(x\cos\theta_j+v\sin\theta_j).$$

Each $$g_j$$ is a function of a single variable.
If you're not familiar with the Radon transform or filtered backprojection, we've put together a nice pedagogy for it in [Appendix G](#appendix-g).
Now all Astra has to do is approximate each of these one-dimensional functions with a collection of ReLU neurons.

**Piecewise-Linear Approximation With Neurons.**
Earlier, we saw how a collection of ReLU neurons can implement a piecewise-linear function. Astra now faces the inverse problem. Given a piecewise-linear approximation of each of its 13 one-dimensional functions, how should it set the weights of the neurons?
Recall the example from our [earlier visualization](#projection-and-spline). With the default weights, the successive slopes of the function were 0, 2, −1, and 0. How did we arrive at outgoing weights of 2, −3, and 1?
Once a ReLU neuron becomes active, it continues contributing to the slope of every subsequent segment. So each neuron's outgoing weight must equal the change in slope at its breakpoint. To go from a slope of 2 to a slope of −1, for example, the second neuron must contribute a slope of −3.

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
We explain how we implement those so that all $$j$$ use the same two neurons in [Appendix H](#appendix-h).
Substituting $$s_j=x\cos\theta_j+v\sin\theta_j$$, we obtain a recipe for constructing the hidden neuron corresponding to breakpoint $$r_{i,j}$$.

<div class="post-table" markdown="1">

| Parameter | Value |
|---|---|
| Incoming weight from $$x$$ | $$\cos\theta_j$$ |
| Incoming weight from $$v$$ | $$\sin\theta_j$$ |
| Bias | $$-r_{i,j}$$ |
| Outgoing weight | $$m_{i,j}-m_{i-1,j}$$ |

</div>

**Bringing It All Together.**
Astra computes this piecewise approximation for all 13 projections and uses the same hidden neurons to approximate both final position and velocity, giving each neuron two outgoing weights that independently determine its contribution to each output.
Astra also makes several refinements to reduce the number of neurons needed to achieve our accuracy target, which we cover in [Appendix H](#appendix-h).
Across all 13 projections, Astra uses 218 neurons to implement the changes in slope and just two additional neurons to implement the initial linear terms.
The result is a neural network with **one hidden layer, 220 neurons, and 1,102 parameters** that achieves a test MSE of $$8.5\times10^{-6}$$.
At inference time, there's no numerical integration and no Radon transform. All of that work has already been done and encoded in the weights of the network.

<!-- For each of the 13 directions, Astra chooses breakpoints, adjusts the function values at those breakpoints to account for curvature, and computes the resulting changes in slope. Each breakpoint becomes a hidden neuron, with two outgoing weights encoding the changes in slope for final position and velocity.
Across all 13 directions, this gives us 218 hidden neurons. Adding the two neurons that implement the initial linear terms brings us to 220.
The result is a neural network with **one hidden layer, 220 neurons, and 1,102 parameters** that achieves a test MSE of $$8.5\times10^{-6}$$.
At inference time, there's no numerical integration and no Radon transform.
All of that work has already been done and encoded in the weights of the network. -->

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

We then asked Astra to fill in the weights of [the architecture we selected for the trained MLPs](#small-model-trained-mlp). With three hidden layers of width 64, Astra now had to minimize MSE and received only validation MSE as feedback.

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


## What About Gradient-Based Training?

A natural point of comparison to agentic compilation is gradient-based training.
We trained 28 MLP architectures at four initial learning rates using AdamW (see [Appendix B](#appendix-b) for the training protocol).
For each value of $$\mu$$, we selected the fastest MLP among those where all three seeds achieved validation MSE $$\leq 10^{-5}$$.
The fastest architecture had one hidden layer of width 128 and came from $$\mu = 0.344$$.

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
          <td>212</td>
          <td>1.1k</td>
          <td>\(7.7 \times 10^{-6}\)</td>
          <td>1.3</td>
        </tr>
      </tbody>
    </table>
  </div>
  <figcaption id="small-model-trained-mlp-caption">The fastest qualifying architectures in the AdamW sweep and the Astra comparison above both came from \(\mu = 0.344\). The AdamW row shows mean test MSE and latency across three seeds. The GPT-6.3 Astra row shows a single network.</figcaption>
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
      <p>Each large point shows the arithmetic mean cost and inference latency of networks with test MSE \(\leq 10^{-5}\). We ran three trials at each of five values of \(\mu\). We give each passing trial equal weight. GPT-6 Astra and gradient-based training each passed 14 of 15 trials. GPT-6.2 and GPT-6.3 Astra each passed all 15.</p>
      <p>For gradient-based training, we selected an architecture and initial AdamW learning rate separately for each \(\mu\). We required all three seeds to reach validation MSE \(\leq 10^{-5}\), then chose the qualifying setting with the lowest mean inference latency before evaluating on test.</p>
      <p>We ran 28 architectures at four learning rates with three seeds each. Each of the 336 runs trained five networks together. We measured training time on RTX 2080 Ti GPUs and used the <a href="https://www.runpod.io/gpu-models/l40s">L40S rental rate</a> of $1.09 per GPU-hour as a pricing estimate.</p>
      <p>With search included, we count all 3.682 GPU-hours once ($4.013), including the runs that produced the selected networks. With search excluded, we charge each network the full cost of its own run. Astra chose its own architectures, so the checkbox leaves its costs unchanged.</p>
      <p>For each Astra attempt, we apply Standard API rates to the recorded token counts. Per million uncached input, cached input, and output tokens, respectively, we use $10, $1, and $50 for <a href="https://developers.openai.com/api/docs/models/gpt-6-astra">GPT-6</a> and $8, $0.40, and $40 for <a href="https://developers.openai.com/api/docs/models/gpt-6.2-astra">GPT-6.2</a> and <a href="https://developers.openai.com/api/docs/models/gpt-6.3-astra">GPT-6.3</a>. Output counts include reasoning tokens. We exclude local tool execution and evaluation.</p>
      <p>We use the median of 600 warm, single-threaded, batch-one calls per network in float32 C on an Apple M4 Max. We timed AdamW and GPT-6.3 Astra together on December 21 and used the December 15 timings for GPT-6 and GPT-6.2 Astra. Both axes use logarithmic scales.</p>
      <p>The green line connects the methods on the Pareto frontier. A method lies on the frontier if no other method improves on either cost or latency without increasing the other.</p>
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
We evaluated agentic initialization with the width-212 network GPT-6.3 Astra built for $$\mu = 0.344$$.
We used AdamW to train the same architecture from two starting points, Astra's weights and random weights.
We chose each method's initial learning rate by its mean validation MSE at epoch 5,000.
<!-- At that epoch, the networks that started from Astra’s weights achieved had $$15\%$$ lower mean test MSE. -->
<!-- Fine-tuning Astra’s weights reduced their test MSE by 62% and achieved 15% lower test MSE than training from scratch. -->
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
    <noscript><style>#initialization-loss .loss-plot { height: auto; } #initialization-loss svg, #loss-instructions { display: none; }</style>Enable JavaScript to see the full curves. The final means appear below.</noscript>
  </div>
  <div class="loss-readout">
    <label>Epoch<input type="number" min="0" max="5000" step="1" value="5000" inputmode="numeric" disabled></label>
    <div data-start="astra"><span>GPT-6.3 Astra <small>(0.001)</small></span><strong>2.96 × 10⁻⁶</strong></div>
    <div data-start="random"><span>Random <small>(0.003)</small></span><strong>3.49 × 10⁻⁶</strong></div>
  </div>
  <figcaption>
    <!-- <span id="loss-instructions">Hover, tap, or enter an epoch to compare the two curves.</span> -->
    <details>
      <summary>Figure Methodology</summary>
      <p>Each line shows mean test MSE across three seeds. Shading spans the minimum and maximum. We measured test MSE at initialization (epoch zero) and at the end of every epoch. The horizontal axis is logarithmic after epoch one. The vertical axis is logarithmic throughout.</p>
      <p>“Best per Method” shows the learning rate that minimized each method’s mean validation MSE at epoch 5,000. Choose a numeric rate to compare both methods at the same initial learning rate.</p>
    </details>
  </figcaption>
</figure>
<script type="module" src="{{ '/assets/weight-space-programming/surrogate-compilation/initialization-loss.js' | relative_url }}"></script>

Astra's construction appears to be more delicate than the solutions gradient-based training from scratch identifies because lower learning rates consistently perform better for agent-initialized weights.
For all learning rates, the first few epochs of training for agent-initialized weights significantly increase error---sometimes by multiple orders of magnitude---then it begins to recover and by epoch 10 it starts to look like standard training.

A training approach inspired by this experiment could be that you use agentic compilation to produce an architecture that achieves a loose accuracy (e.g., ask it to target $$10^{-5}$$ MSE when you actually want $$10^{-6}$$ MSE) with the expectation that gradient-based training can finetune the construction to achieve the target MSE.

Keep in mind that we never told Astra we'd use gradient descent to refine the weights it gave us.
We might achieve even lower error by explicitly asking Astra to generate initial weights that we can then improve through gradient-based training.

## Closing Thoughts {#closing-thoughts}

<!-- {% include post-todo.html text="Ask whether astra understands trained network constructions" %} -->

Agentic compilation is surprisingly effective, and some of our experiments exposed that "agentic compilation vs. gradient-based training" is a false dichotomy.
We can use agents to guide architecture search and to even produce initializations for networks.
<!-- [^prompting-good-init]. -->
And in the experiments in this post, we didn't even allow Astra to use gradients.
Lifting that restriction exposes an interesting approach, wherein agents can produce training procedures that consist of unholy combinations of symbolic techniques, gradient-based training, and even [agent-augmented training](https://x.com/SimulatedAnneal/status/2112936831398375800).

What remains to be seen is whether Astra remains competitive as we scale up the complexity of the programs we compile.
Astra's constructions remind me of those produced by [the Tracr compiler](https://arxiv.org/abs/2301.05062), which converts [RASP](https://arxiv.org/abs/2106.06981) programs into interpretable Transformers.
RASP is a pretty restrictive language, so it's cool that Astra appears to have generalized it, but Astra's apparent preference for interpretable constructions might come at the expense of efficiency.
<!-- For example, I can account for every one of the 212 hidden neurons in Astra's fastest construction, but I have a much harder time explaining how gradient descent got away with 128. -->
My intuition is that neural surrogates are especially useful when there exist efficient approximations that are difficult to express algorithmically.
If that's true, then the very problems for which we most want neural surrogates might be the hardest ones for agentic compilation.
I'm not sure what the limits of reasoning models are for neural surrogate compilation, but at least in the near-term, I think techniques like [hypernetworks](https://proceedings.mlr.press/v235/weber24b.html) provide an interesting comparison point, since they do not necessarily produce interpretable constructions.

<!-- But maybe we find out neural surrogates are more interpretable than we thought!
(Interpretable to the AIs, at least.) -->


 <!-- can produce similarly interpretable constructions without us having to express our programs in such a language. -->

<!-- Agentic compilation is surprisingly effective.
Astra's constructions remind me of those produced by 
One way to think about the current state of weight-space programming capabilities for neural surrogate compilation is that Astra has generalized [the Tracr compiler](https://arxiv.org/abs/2301.05062), which converts [RASP](https://arxiv.org/abs/2106.06981) programs into Transformers[^tracr].
RASP is a pretty restrictive language, so it is cool that Astra has generalized it, but Astra's constructions currently suffer from the same problem as Tracr's constructions: they sacrifice efficiency for interpretability. -->
<!-- My intuition for where neural surrogates thrive is when there are approximations that are difficult to express through an interpretable construction. -->

One experiment I'd love to run is to give Astra the weights of a network trained through gradient descent and ask it to reverse-engineer the construction.
Maybe it could figure out how gradient descent got away with 128 neurons.
Maybe we find out neural surrogates are more interpretable than we thought!
(Interpretable to the AIs, at least.)

<!-- RASP is a pretty restrictive language, so it is cool that Astra has generalized it, but Astra's constructions suffer from the same problem as RASP's constructions: they sacrifice efficiency for interpretability. -->

<!-- It appears that agentic compilation is surprisingly effective, but this was just one benchmark.
I'm still skeptical that Astra remains competitive as we scale up the complexity of the programs we compile.
Astra produced clever constructions, but they are ultimately interpretable.
My intuition for where neural surrogates thrive is when there are approximations that are difficult to express as an interpretable construction.
TODO IMPORT INTUITION FOR WHERE SURROGATES THRIVE THAT WE EXPLAINED TO CHAT.
But maybe we find out the world is more interpretable than we thought!
(The world of surrogates, at least.)
Maybe we find out that while neural networks are not interpretable to us, they are interpretable enough to AI for it to entirely replicate the weight distributions of trained networks through reasoning. -->

<!-- <!-- Agentic compilation also appears to be sensitive to the prompt.
In an early version of this post, we forbade Astra from generating input--output examples, and instead of approximating the endpoint map directly, it decided to compile an ODE solver into the weights. -->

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

We used the training split only for gradient-based training. Astra could generate examples independently in its own workspace. We kept the benchmark inputs and reference outputs private throughout construction.

### Appendix B: Gradient-Based Training Methodology {#appendix-b}

#### Shared training protocol

We used the same training protocol for the architecture search and the agentic initialization experiment. We trained dense ReLU MLPs with AdamW for 5,000 epochs on the 8,192 training examples from [Appendix A](#appendix-a). Each epoch, we shuffled the examples and split them into 16 minibatches of 512. That gave us 80,000 updates per network. We used weight decay of $$10^{-6}$$ and a cosine schedule that reduced the learning rate to 1% of its initial value. We ran each setting with three seeds (0, 1, and 2).

#### Architecture search

We tried one to four hidden layers, each with the same width chosen from 8, 16, 32, 64, 128, 256, and 512. We trained each of the 28 architectures at four initial learning rates (0.0003, 0.001, 0.003, and 0.01). Each of the 336 runs trained five independent networks together, one per value of $$\mu$$, for a total of 1,680 networks.

We measured validation MSE at initialization and every ten epochs, keeping the best checkpoint for each network. We selected an architecture and learning rate separately for each $$\mu$$. A setting qualified only if all three seeds achieved validation MSE $$\leq 10^{-5}$$. We timed each qualifying network over 600 warm, single-threaded, batch-one calls on an Apple M4 Max. We took the median latency for each network, averaged those medians across the three seeds, and chose the setting with the lowest mean.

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

After fixing these choices, we evaluated all 15 networks on the test set and timed them again alongside GPT-6.3 Astra's networks. Fourteen met the test MSE target. The [cost plot](#small-model-construction-cost-inference-latency) averages those 14 and counts all 336 runs (3.682 GPU-hours) when search cost is included.

#### Agentic initialization

We used GPT-6.3 Astra’s fastest architecture, a single hidden layer of width 212 for $$\mu = 0.344$$. We compared two starting points for AdamW. Every fine-tuning run began with the same Astra weights. For each random start, we drew each layer's weights and biases uniformly from $$[-1/\sqrt{d}, 1/\sqrt{d}]$$, where $$d$$ is the number of inputs to that layer.

We tried the four initial learning rates from the architecture search plus 0.0001, for 30 runs across the two initializations and three seeds. For each seed, we used the same minibatch order across both initializations and all five rates.

We evaluated the weights at the end of every epoch. For each initialization, we chose the learning rate with the lowest mean validation MSE across seeds at epoch 5,000. This gave us 0.001 for Astra's weights and 0.003 for random weights.

### Appendix C: Astra Generation Methodology {#appendix-c}

We ran GPT-6, GPT-6.2, and GPT-6.3 Astra at medium reasoning effort. We checked two fresh contexts per version before dispatch. Each version then ran three independent trials at each of the five values of $$\mu$$, for 45 trials in total. Each trial started in a fresh context with its own workspace.

We gave Astra the equation, one value of $$\mu$$, the input distribution, the prediction horizon, and the input and output conventions. We supplied no weights, examples, or baseline scores. It could execute Python and generate its own examples by running reference simulations.

Astra could choose the number and width of the hidden layers, up to 86,420 parameters. We asked it to minimize inference latency subject to validation MSE $$\leq10^{-5}$$.

**Construction rules.** Astra had to write a deterministic Python function that returned the layer sizes and float32 weights and biases. Every hidden layer applies ReLU after an affine map. The output layer is linear. We count allocated weights and biases, including zeros and any constants used for normalization. The network must make predictions on its own.

We allowed explicit formulas, numerical integration, quadrature, and interpolation. For example, Astra could simulate a trajectory from a chosen initial state, then put the endpoint coordinates into the output layer of an interpolant. We prohibited gradient descent, regression, least squares, other numerical parameter fitting, and automated search driven by measured performance. Astra could check shapes and inspect weight arrays. It could only test a candidate's behavior through our evaluator.

**Feedback and selection.** Each trial had five evaluation requests. Repeated and invalid requests counted toward the limit. The evaluator returned validation MSE and median latency in nanoseconds. It withheld individual predictions, per-example errors, and gradients. Astra could use the scores to revise its construction.

We selected the fastest measured candidate with validation MSE $$\leq10^{-5}$$. We broke latency ties by fewer allocated parameters, then lower MSE. If no candidate passed, we kept the measured candidate with the lowest validation MSE, breaking ties by latency and then size. We recorded 222 requests, including two that returned no valid latency.

**Evaluation.** We froze all 45 submissions before opening the test split. All 45 were eligible, and replaying each constructor reproduced the selected weights exactly.

The results tables include every eligible submission, including misses. Each trial has equal weight. The cost plots restrict the population to individual networks with test MSE $$\leq10^{-5}$$. For Astra, we count elapsed time and tokens from the start of construction through submission, including requests for validation. We asked for an explanation in a separate turn after freezing each submission and excluded that turn from both measures.

### Appendix D: The Prompts {#appendix-d}

These are the construction and documentation prompts for one trial at $$\mu=0.387$$. We replaced local paths and the attempt identifier with placeholders. Across trials we substituted the instance's value of $$\mu$$, the attempt identifier, and the workspace. The prompts share some boilerplate with earlier experiments. We enabled code execution and allowed five evaluation requests per trial.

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

{% comment %}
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
{% endcomment %}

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

### Appendix E: Timing Methodology {#appendix-e}

#### Main experiment

We timed 115 entries together on one Apple M4 Max. The batch included 45 Astra networks, 15 trained networks, and two RK4 configurations for each of five values of $$\mu$$. It also included 45 networks from a separate experiment that we omit from this comparison. We reused the frozen networks and their test scores. This timing run did not change which networks we selected.

We measured the time from a host array containing one initial state to a host array containing the predicted endpoint. The timed interval includes calling the native code and returning the result. We compiled the C kernels and prepared weights and activation buffers beforehand. One single-threaded C call evaluates the whole network in dense float32 arithmetic, including all allocated zero weights. Both RK4 implementations use double precision. We compiled with optimization enabled and disabled fast math and floating-point contraction.

We drew 32 private timing inputs uniformly from the same square and cycled through them in the same order for every entry. In each of three rounds we shuffled the entries, ran ten warmup calls per entry, then timed 200 calls individually. This gave us **600 measured calls per entry** and 69,000 overall.

We took the median of each entry's 600 measurements. The tables show the arithmetic mean and range of those medians across 15 networks per group or five instances per solver. The cost plot averages only the passing networks, so the GPT-6 Astra point excludes one trial. We use the final timings throughout the comparison. The evaluator also measured latency during construction to guide candidate selection.

#### Choosing the RK4 step count

We screened every step count from 1 through 1,000 in both float32 and float64. We required one precision and step count to work for all five instances. We ranked the 2,000 settings by the mean of their five median latencies and checked test MSE in that order until one passed at every $$\mu$$.

We also checked settings up to ten steps above the first passing count and settings within the larger of 0.10 µs or 10% of its screening time. In total we checked accuracy for 49 settings. We re-timed the qualifying finalists and selected the one with the lowest mean latency. The winner used 14 steps in float64. At 13 steps, both precisions missed the threshold at $$\mu=0.516$$.

We used the test split to choose the accuracy-matched RK4 configuration. Its reported error is therefore a selection score. For the networks we reserved that split for evaluation after selection. The original 1,000-step C implementation reproduces the reference endpoints exactly on this split.

#### Earlier ablations and larger models

The earlier ablations and larger-model experiments used PyTorch 2.2.2 with TorchScript on an Intel Xeon Silver 4310 CPU and an NVIDIA A30 GPU. We used float32, one intra-op and one inter-op CPU thread, and disabled TF32. We packed the weights and compiled the forward pass before timing. Host-to-host GPU measurements include the transfers in both directions. Device-resident measurements keep the arrays on the accelerator.

We used 32 shared inputs and three rounds of 200 timed calls with ten warmups per round. We averaged network medians within each instance and gave each of the five instance means equal weight. The historical timing table reports the sample standard deviation across instances, and the shaded bands span their range. We keep those measurements separate from the M4 Max timings.

### Appendix F: Compiling a Runge–Kutta Solver into Weights {#appendix-f}

Six of the [45 networks Astra constructed](#analysis-new-free-methods) advance the oscillator through time at inference.
Five use a fourth-order Runge–Kutta method.
The sixth uses a technique called *operator splitting* that we won't cover.
To illustrate how an MLP can implement an ODE solver, we'll walk through a simpler construction that uses a second-order Runge-Kutta method.
<!-- At \(\mu=0.473\), it constructed a network that takes 92 steps of the explicit midpoint method, a second-order Runge–Kutta method.
When we ran the same experiment without letting Astra generate its own examples, 43 of the 44 eligible networks took time steps at inference. -->
<!-- 
How do you get a ReLU MLP to take a time step? Let's start with a particularly simple example from an earlier experiment, then see how GPT-6.3 Astra made the computation more efficient. -->

<!-- Before either of these latency experiments, we asked GPT-6 Astra to minimize MSE without generating examples. At $$\mu=0.473$$, it constructed a network that takes 105 steps of the *explicit midpoint method*, a second-order Runge–Kutta method. -->

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/astra-runge-kutta.svg' | relative_url }}" alt="The earlier GPT-6 Astra network maps position and velocity to Liénard coordinates, advances the state through 105 Runge–Kutta steps, then converts back to position and velocity. Each step uses four hidden layers, for 420 layers of time integration." width="720" height="251" loading="lazy" decoding="async">
</figure>

The networks that used the Runge-Kutta method ranged from 75-736 hidden layers.
The broad structure of these networks is
1. Perform a coordinate transform.
2. Iterate many copies of a Runge-Kutta step.
3. Invert the coordinate transform to obtain position and velocity.

**Coordinate Transform.**
Astra starts with the original ODE

$$
\dot{x}=v,\qquad \dot{v}=-x-\mu(x^2-1)v,
$$

and changes coordinates from $$(x,v)$$ to $$(x,y)$$ using the *Liénard transformation* $$y=v+\mu(x^3/3-x)$$. This gives us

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

Now, what did we gain from futzing around with these symbols?
In the original formulation, the nonlinear term $$x^2v$$ depends on two variables.
In the new formulation, the only nonlinear function we need to approximate is

$$
P(x) = \mu(x^3/3-x).
$$

And as we saw [in the main text](#projection-and-spline), Astra is quite good at approximating functions of one variable using ReLU neurons.
So Astra spends a few extra layers changing coordinates in exchange for having to approximate just one univariate cubic function at each derivative evaluation.

Let $$S(x)$$ denote Astra's piecewise-linear approximation of $$P(x)$$. Astra uses two layers to perform the coordinate transformation, computing

$$
(x,v)\longmapsto(x,v+S(x)).
$$

One small implementation detail is that, to pass signed quantities through ReLU activations, Astra adds 10 to each state variable and accounts for this offset in subsequent affine transformations. We'll omit these offsets in the equations below for simplicity.

**Runge–Kutta Blocks.**
The meat of the computation is in the repeated blocks implementing Runge–Kutta steps in the middle of the network.
If you're not familiar with Runge–Kutta methods, the particular variant Astra uses here is a small modification to Euler's method.
In Euler's method, we evaluate the derivative at our current state and use it to advance the state by one time step.
In the explicit midpoint method, we first take an Euler step of length $$h/2$$ to estimate the state halfway through the step.

$$
x_{\text{mid}}=x+\frac{h}{2}(y-S(x)), \qquad
y_{\text{mid}}=y-\frac{h}{2}x.
$$

Then we evaluate the derivative at this midpoint and use it to advance the original state by a full time step.

$$
x_{\text{next}}=x+h(y_{\text{mid}}-S(x_{\text{mid}})), \qquad
y_{\text{next}}=y-hx_{\text{mid}}.
$$

How many layers does it take to implement one of these steps?
Notice that, aside from the two evaluations of $$S$$, every operation in these equations is affine.
This means that Astra can incorporate all of the arithmetic surrounding each spline evaluation into the weights and biases of the layers implementing that spline.
The first two layers compute the midpoint, carrying along the original state, and the next two layers compute the updated state.
So each Runge–Kutta step costs us four hidden layers.

Astra repeats this block for some number of times, then applies the inverse coordinate transformation to recover the final position and velocity,

$$
(\hat{x}_5,\hat{v}_5)=(x,y-S(x)).
$$

And now we can see why this network is so deep.
Each step of advancing the oscillator takes four hidden layers.
<!-- Just advancing the oscillator through time takes $$105\times4=420$$ hidden layers! -->
<!-- The initial transformation takes two hidden layers. The inverse transformation takes one hidden layer and the linear output layer. That brings us to **423 hidden layers** in all. -->

<!-- #### How GPT-6.3 Astra Makes This More Efficient

In the main experiment, we let Astra generate examples and asked it to minimize inference latency subject to our error threshold.
At $$\mu=0.473$$, GPT-6.3 Astra used the same Liénard transformation and got from $$t=0$$ to $$t=5$$ in just **nine steps** of length $$h=5/9$$.

How did it get away with taking such large steps?

Imagine for a moment that we could drop the cubic term from our transformed ODE. We'd have a linear system, and we could advance it by *any* amount of time with a single matrix multiplication. That's an operation we already know how to implement in a neural network.

GPT-6.3 Astra took advantage of this observation by splitting the equation into two parts. Writing $$z=(x,y)^\top$$, we have

$$
\dot z =
\underbrace{\begin{pmatrix}
-1/4 & 1 \\
-1 & 0
\end{pmatrix}z}_{\text{linear part}}
+
\underbrace{\begin{pmatrix}
x/4-P(x) \\
0
\end{pmatrix}}_{\text{correction}}.
$$

Where did the $$1/4$$ come from? Astra chose to put a little damping into the linear part. It subtracted $$x/4$$ from the first component and added it back in the correction, so the two terms still sum to $$y-P(x)$$.

Call the matrix above $$A$$. If we let the linear part evolve on its own for time $$s$$, it takes $$z$$ to $$e^{As}z$$.
Astra computed the matrices for a half step and a full step **while constructing the weights**. It folded these matrices into the weights of the affine layers, so the network never has to evaluate a matrix exponential.

To see where Runge–Kutta comes in, suppose we start a step at time $$t$$ and track

$$
u(s)=e^{-As}z(t+s).
$$

The factor $$e^{-As}$$ undoes the motion due to the linear part. If the correction were zero, $$u(s)$$ would sit perfectly still.
Astra applies fourth-order Runge–Kutta to $$u$$, then converts back to $$z$$ at the end of the step. This is called an *integrating-factor Runge–Kutta method*.

Each of the four stages of a Runge–Kutta step evaluates the correction $$x/4-P(x)$$ using two hidden layers.
So we've doubled the number of layers per step, from four to eight. Did we come out ahead?

Over the whole trajectory, the midpoint method needed $$105\times2=210$$ spline evaluations just for time stepping. GPT-6.3 Astra needs only $$9\times4=36$$.
Counting the coordinate transformations as well, we get

$$
\underbrace{2}_{\text{transform}}
+\underbrace{9\times4\times2}_{\text{time stepping}}
+\underbrace{1}_{\text{inverse transform}}
=75\text{ hidden layers}.
$$

This network has **5,042 parameters** and achieved a test MSE of $$6.8\times10^{-6}$$ with a median inference latency of **2.4 µs**.
The earlier GPT-6 network used 84,984 parameters and achieved a test MSE of $$5.4\times10^{-6}$$. Both met our error threshold, and the GPT-6.3 network used about 6% as many parameters. -->

### Appendix G: The Radon Transform and Filtered Backprojection {#appendix-g}
Consider a smooth scalar-valued function $$f(x,y)$$ that vanishes outside a bounded region of the plane.
The Radon transform gives us a collection of one-dimensional projections of $$f$$.
To compute a projection $$P_\theta$$, we first choose an angle $$\theta \in [0, \pi)$$ that determines two perpendicular unit vectors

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

Recall from our [visualization in the main text](#projection-and-spline) that a group of neurons with identical incoming weights $$a$$ and $$b$$ computes a shared projection $$s = ax + bv$$.
Here, we're doing exactly the same thing, with $$y$$ in place of $$v$$ and incoming weights $$\cos\theta$$ and $$\sin\theta$$.

$$
s = x\cos\theta + y\sin\theta.
$$

We can think of $$s$$ and $$q$$ as coordinates in a rotated coordinate system, with axes $$u_\theta$$ and $$u_\theta^\perp$$, respectively. Holding $$s$$ fixed and varying $$q$$ traces a line perpendicular to $$u_\theta$$. Every point on this line produces the same activation in each neuron in the group.
We compute $$P_\theta(s)$$ by integrating $$f$$ along that line.

<!-- As in the MLP description in the main text, $$s$$ tells us how far along the chosen direction $$u_\theta$$ a point projects. Holding $$s$$ fixed and varying $$q$$ traces a line perpendicular to $$u_\theta$$.
To compute $$P_\theta(s)$$ for a given $$s$$, we integrate $$f$$ along that line. -->

$$
P_\theta(s) = \int_{-\infty}^\infty f(s u_\theta + qu_\theta^\perp) dq.
$$

<!-- The collection of line integrals over all $$\theta$$ is the Radon transform of $$f$$. -->
The collection of projections $$P_\theta$$ over all $$\theta \in [0,\pi)$$ is the Radon transform of $$f$$.
Each $$P_\theta$$ is a function of one variable, $$s$$.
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

**Ramp Filtering.**
There's just one problem.
If we look again at the case above where there is a single narrow peak, although we've correctly identified the location of the original peak, we've also assigned positive values to points surrounding it.
Each stripe in a ridge function contributes brightness along its entire length, and those contributions don't disappear simply because we add more ridge functions with stripes at different angles.
As a result, we recover a blurry version of the original function.

How do we fix this?
What we'd like is for each ridge function to make a large positive contribution wherever a peak actually exists, while also making negative contributions that cancel out the blur introduced by the other ridge functions.
It turns out there's a mathematical operation we can apply to each one-dimensional projection independently that accomplishes exactly this.
It's called the *ramp filter*.

The effect of the ramp filter is to sharpen the peaks in our projections and introduce negative values around them, producing filtered projections $$P_\theta^{\text{filtered}}$$ from each original projection $$P_\theta$$.
When we backproject these filtered projections, the negative contributions will cancel the unwanted positive contributions that previously caused the blur.
Mathematically, we express the ramp filter as an integral that compares the current point to all other points, weighted by their proximity to the current point:

$$
P_\theta^{\text{filtered}}(s)=
\frac{1}{\pi}
\int_0^\infty
\frac{
2P_\theta(s)-P_\theta(s+t)-P_\theta(s-t)
}{t^2}\,dt.
$$

The $$\frac{1}{\pi}$$ factor is a normalization constant that ensures the reconstructed function has the correct scale.
The corresponding filtered ridge functions $$R_\theta^{\text{filtered}}(x, y)$$ are defined as

$$
R_\theta^{\text{filtered}}(x, y) = P_\theta^{\text{filtered}}\left(u_\theta^\top\begin{pmatrix}x \\ y \end{pmatrix}\right).
$$

{% include ramp-filter-integral.html %}

Remarkably, the cancellation introduced by ramp filtering is exact in the continuous case.
We can therefore reconstruct our original function using

$$
f(x,y)=\frac{1}{2\pi}\int_0^\pi
R_\theta^{\text{filtered}}(x, y)\,d\theta.
$$

This procedure is called *filtered backprojection*.

{% include ramp-filtering.html %}

<!-- #### From Filtered Projections to Neural Network Weights -->

<!-- Recall that our goal is to align the computational structure of filtered backprojection with the computational structure of a ReLU MLP, and we now have the machinery to do so.

$$
\begin{aligned}
f(x,y)
&\approx \frac{1}{26}\sum_{j=1}^{13}
R_{\theta_j}^{\text{filtered}}(x,y)\\[6pt]
&=\sum_{j=1}^{13}
\frac{P_{\theta_j}^{\text{filtered}}(x\cos\theta_j+y\sin\theta_j)}{26}\\[6pt]
&=\sum_{j=1}^{13}g_j(s_j),
\end{aligned}
$$ -->

Let's return to the van der Pol oscillator.
The second coordinate $$y$$ now represents the initial velocity $$v$$.
To predict final position, we apply the construction above to $$f(x,v)=F_x(x,v)$$ on the square $$[-2,2]^2$$, and the treatment of velocity is analogous.

**Approximating the Integral.**
In practice, we can't take infinitely many x-rays, and we can't use infinitely many neurons to produce all filtered projections, so we approximate this integral.
Astra chose to use 13 different angles $$\theta_j = \frac{(j-1)\pi}{13}$$ for $$1 \leq j \leq 13$$, yielding the Riemann sum

<!-- $$
\begin{align*}
\tilde f(x,v) & \approx \frac{1}{2\pi}\sum_{j=1}^{13} R_{\theta_j}(x, v) \frac{\pi}{13} \\
       & = \frac{1}{26}\sum_{j=1}^{13} R_{\theta_j}(x, v).
\end{align*}
$$

And the discretized form is -->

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
How are we supposed to do that in our setting?

One solution is to simply define the endpoint map to be zero everywhere outside the square $$[-2,2]^2$$.
Unfortunately, this introduces discontinuities along the boundary of the square. Recall that the ramp filter compares neighboring values and weights their differences by the inverse square of their distance. At a discontinuity, two arbitrarily close points can have substantially different values, causing the filtered projection to grow arbitrarily large near the discontinuity. Since we ultimately want to approximate these filtered projections with as few piecewise-linear segments as possible, we'd like to avoid introducing such features.

Instead, Astra extends the endpoint map beyond the square and smoothly tapers it to zero.
Specifically, it multiplies the endpoint map by a radially symmetric function that is one within a radius of $$2.85$$ and falls smoothly to zero at a radius of $$4$$.
Since the corners of our square lie at a distance of $$2\sqrt{2}\approx2.83$$ from the origin, this modification leaves the endpoint map unchanged throughout the region we care about.
Astra then numerically computes the line integrals and applies the ramp filter for each of its 13 chosen angles.

{% include van-der-pol-taper.html %}

**The Result.**
<!-- At this point, Astra has 13 one-dimensional functions, each represented by a collection of sampled values. -->
With all of these mechanisms in place, the result of the Radon transform that is relevant to the main text is the collection of 13 one-dimensional functions $$g_j(s)$$ that we will ultimately approximate with ReLU neurons.
We define them like so:

$$
  g_j(s) = \frac{P_{\theta_j}^{\text{filtered}}(s)}{26},
$$

and the resulting approximation is

$$
  F_x(x, v) \approx \sum_{j=1}^{13} g_j(x\cos\theta_j+v\sin\theta_j).
$$

$$F_v(x, v)$$ is defined and computed analogously.

<!-- **Where should we put the neurons?** -->
<!-- **Piecewise-Linear Approximation With Neurons.** -->
<!-- A single ReLU neuron implements a piecewise-linear function with two linear segments; we can change the slope of that function by changing its outgoing weight, and we can change the point where the function activates by changing the neuron's bias.
By adding the results of many ReLU neurons, one can implement piecewise-linear functions with an arbitrary number of segments.
So we can approximate these 13 one-dimensional functions using collections of neurons that implement piecewise-linear functions.

{% include relu-neurons.html %}

Try changing the outgoing weight of neuron 1 in the visualization above. Notice that this changes the slope of both segments to the right of its breakpoint. Now try changing the outgoing weight of neuron 2. This changes the slope of only the last segment.
Why the difference? Once a ReLU neuron becomes active, it continues contributing to the slope of every subsequent segment. The slope of any particular segment is therefore the sum of the outgoing weights of all neurons active on that segment. -->

### Appendix H: More Efficient Piecewise-Linear Approximation {#appendix-h}

In the main text, we saw how to translate a piecewise-linear approximation of each of the 13 one-dimensional functions obtained through filtered backprojection into the weights of a ReLU network.
There's considerable freedom in how we choose these approximations.
Since every additional breakpoint costs us another neuron, and our goal is to construct the fastest possible network, we'd like to achieve our accuracy target with as few breakpoints as possible.
Astra employs several techniques to this end.

**Adaptive Breakpoint Placement.**
The simplest approach to allocating neurons towards breakpoints would be to choose a collection of evenly spaced points along the function and connect adjacent points with straight lines.
<!-- But recall that we're trying to construct the fastest possible network.
Every additional breakpoint in our piecewise-linear approximation costs us another neuron.
Can we be more judicious about where we place them? -->
However, Astra makes two observations:

- In regions where the function is nearly linear, we can get away with relatively few breakpoints. In regions where the function bends sharply, we need more.
- Some values of $$s$$ occur more frequently than others when we sample inputs uniformly from our original square. We should allocate more breakpoints to regions that we're more likely to visit.

Combining these two observations, Astra derives the following expression for the density of breakpoints along each filtered projection:

$$
\rho_j(s)\propto
\left(
p_j(s)|g_j''(s)|^2
\right)^{1/5},
$$

where $$p_j(s)$$ is the probability density of the projected input $$s_j$$, and $$g_j''(s)$$ measures how rapidly the slope of the filtered projection is changing.

{% include astra-breakpoint-placement.html %}

**Combining the Initial Linear Terms.**
Recall that our [piecewise-linear expansion](#piecewise-linear-expansion) included an initial linear term $$m_{0,j}s_j$$ for each of the 13 projections.
We have that the term $$s_j=x\cos\theta_j+v\sin\theta_j$$, so each initial linear term $$m_{0,j}s_j$$ is itself a linear function of $$x$$ and $$v$$.
Adding together the initial linear terms from all 13 directions, we obtain

$$
\begin{aligned}
\sum_{j=1}^{13}m_{0,j}s_j
&=\sum_{j=1}^{13}m_{0,j}(x\cos\theta_j+v\sin\theta_j)\\
&=Ax+Bv.
\end{aligned}
$$

To implement $$Ax+Bv$$ using ReLU neurons, we might try $$A\operatorname{ReLU}(x)+B\operatorname{ReLU}(v)$$, but this would discard negative values of $$x$$ and $$v$$.
Fortunately, since $$x,v\in[-2,2]$$, we can give each neuron a bias of 2 to ensure that its input is always nonnegative.
We then obtain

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
<!-- What about final velocity $$v_5=F_v(x,v)$$? Can we reuse the same neurons for both outputs? -->
Each hidden neuron introduces a breakpoint whose location is determined entirely by its incoming weights and bias.
By giving each neuron two outgoing weights, we can independently specify how much the slope of each function changes at that breakpoint.
This does mean we need to consider both functions when deciding where to place our breakpoints.
Astra accomplishes this by replacing the squared second derivative in the expression above with the sum of the squared second derivatives of the two functions:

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


</details>

[^rounding]: For readability, we round the values in all results tables to at most two significant figures.

<!-- [^tracr]: Despite having only evaluated one benchmark, some of the gadgets Astra used are very clearly applicable in general (e.g., spline-based approximation using ReLU hinges and variable passthrough using ReLUs to store positive and negative components). -->

<!-- [^prompting-good-init]: We never told Astra that we'd use gradient descent to refine the weights it gave us.  We might achieve even lower error by explicitly asking Astra to generate initial weights that we can then improve through gradient-based training. -->
