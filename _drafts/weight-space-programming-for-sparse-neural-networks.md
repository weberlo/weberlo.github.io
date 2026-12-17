---
layout: post
# title: "Towards Sparse Weight-Space Programming"
title: "Weight-Space Programming for Sparse Neural Surrogates"
permalink: /blog/weight-space-programming-for-sparse-neural-networks/
excerpt: "We asked Astra to construct sparse neural networks that solve an ODE without training, then compared its networks with trained and pruned baselines."
---

<link rel="stylesheet" href="{{ '/assets/weight-space-programming/post.css' | relative_url }}">
<script id="post-mathjax" defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js" integrity="sha384-KKWa9jJ1MZvssLeOoXG6FiOAZfAgmzsIIfw8BXwI9+kYm0lPCbC6yTQPBC00F1/L" crossorigin="anonymous"></script>

<div class="post-summary" id="tldr" markdown="1">

**<span aria-hidden="true">🤏</span> TL;DR**

We asked Astra to generate sparse neural networks that simulate an ODE without training, and found it could only generate low-error networks when it used architectures with $$\mathord{\approx} 28$$-$$119$$ times as many layers as standard trained neural networks.  When prompted to target architectures that trained neural networks achieve strong performance on, Astra-generated networks achieved test errors that were multiple orders of magnitude worse.

We analyzed the constructions Astra used and found that, for the networks it generated that matched trained neural network error, it had compiled an ODE solver into the model weights.

</div>

**Contents**

* Contents
{:toc}

<script src="{{ '/assets/weight-space-programming/appendix.js' | relative_url }}" defer></script>

The frontier models can finally [reason about weight space](https://rikiyat.github.io/blog/weight-space-programming/), and these recent improvements have piqued the interest of many.
The results looked promising enough that we considered using agent-generated weights as a baseline in my research area: *neural surrogate compilation*.

Neural surrogate compilation is the process of converting programs into neural networks that approximate the behavior of those programs, and we call the resulting neural networks *neural surrogates*.
It sounds like a strange idea, but there are practical benefits; the three I always mention are wall-clock speedups, improved simulation accuracy, and gradient-based optimization.
Read [my group's survey paper](https://dl.acm.org/doi/10.1145/3486607.3486748) if you’re interested in how neural surrogates achieve these feats, because for the rest of the post, I’m going to assume you’re on board with the program.

We’ve been sitting on some results for a while that show, relative to standard dense model execution, one can further improve the wall-clock performance of neural surrogates using sparsity.  The standard approach to producing sparse neural networks is the very compute-intensive process of iterative magnitude pruning, where one repeatedly prunes and retrains a network.  So we started thinking: can agent-generated weights shortcut this process?

Before we begin in full, I want to put up a big disclaimer: **we’re not trying to achieve wall-clock speedups over programs in this post**.  We’re going to look at a small-scale benchmark that serves as a microcosm of the setting where sparse neural surrogates achieve speedups over programs, but the chief goal of this post is to assess the ability and cost-effectiveness of Astra for generating sparse weights, relative to standard training and pruning methods.

## The Experiment {#the-experiment}

We asked Astra to construct neural networks that approximate the solution of an ordinary differential equation (ODE).  Then we compared those networks with ones we trained using AdamW and compressed using iterative magnitude pruning (IMP).

### The Benchmark

Since Astra is expensive, and this is a mere blog post, we only evaluate on one benchmark: [the van der Pol oscillator](https://en.wikipedia.org/wiki/Van_der_Pol_oscillator):

$$
\dot{x}=v,\qquad \dot{v}=-x-\mu(x^2-1)v,
$$

where $$x$$ is the position and $$v$$ is the velocity.  This is a second-order ODE that is non-conservative and oscillatory with nonlinear damping.  It was originally created to model vacuum tube triode circuits in early radios.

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
      <span>Drag the starting point.</span>
      <output id="oscillator-start-state" aria-atomic="true">\(x_0\) = <span data-start-x>1.50</span>, \(v_0\) = <span data-start-v>0.00</span></output>
    </div>
    <div class="oscillator-controls">
      <button type="button" data-play>Play</button>
      <label class="oscillator-time">Time <input type="range" data-time min="0" max="5" step="0.005" value="0"></label>
      <output aria-live="off">\(t\) = <span data-clock>0.00 / 5.00</span></output>
    </div>
  </div>
  <img src="{{ '/assets/weight-space-programming/van-der-pol-oscillator.png' | relative_url }}" alt="Phase-space trajectories for the five van der Pol oscillator instances, plotted as velocity against position." width="1356" height="832" loading="lazy" decoding="async" data-oscillator-fallback>
  <figcaption>The five oscillators share an initial state, set by default to \(x = 1.5\) and \(v = 0\). The dashed box marks the benchmark’s initial-state domain. Arrows show the flow field at \(\mu = 0.430\).</figcaption>
</figure>
<script type="module" src="{{ '/assets/weight-space-programming/oscillator-plot.js' | relative_url }}"></script>

We instantiated five instances of the van der Pol oscillator, instantiating $$\mu$$ as

$$\mu\in\{0.344,0.387,0.430,0.473,0.516\}.$$

Each network takes an initial state $$(x(0),v(0))$$ and predicts the state five time units later, $$(x(5),v(5))$$.  We sampled initial states uniformly from $$[-2,2]^2$$.  More details in [Appendix A](#appendix-a).

### Target Architecture

We searched for the smallest MLP that achieves 1e-5 validation error through standard gradient-based training, and we target the highest sparsity that maintains validation error within one standard deviation of the dense model, which is called the *matching sparsity*.  The architecture we arrived at had three hidden layers, each with width 64, and across ODE instances, the matching sparsity was 36-49%.  More details in [Appendix B](#appendix-b).

### Task Variants

The prompt “generate a sparse neural network that acts as a solution of this ODE” has a lot of degrees of freedom, so to better understand where Astra succeeds and fails, we consider a few concretizations of the task:

1. **Generate a sparse network from scratch (fixed topology):** Given just the problem description, generate sparse weights for the network, using the architecture we selected above.
2. **Generate a sparse network from scratch (free topology):** Given just the problem description, generate sparse weights for the network, allowing Astra to choose the architecture it targets, with the constraint that it must have ≤10x the number of dense parameters as our selected architecture.
3. **Sparsify a supplied dense network:** Given a trained dense network, produce a sparse version.

In each variant above, the sparse network Astra generates must have the same number of nonzero parameters as the pruned networks.  Alongside these concretizations, we also include some dense baselines:

1. **Generate a dense network from scratch (fixed topology):** Given just the problem description, generate dense weights for the network, using the architecture we selected above.
2. **Generating a dense network from scratch (free topology):** Given just the problem description, generate dense weights for the network, allowing Astra to choose the architecture it targets, with the same constraints as the sparse variant.

The methodology is in [Appendix C](#appendix-c) and the prompts we used for each variant are in [Appendix D](#appendix-d).

### Results
<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/test-error-averaged-mu-astra-dense-free.webp' | relative_url }}" alt="The trained models and Astra Dense Free have the lowest test error. Astra Sparse Free trails Dense Free, and the fixed-topology variants have higher errors." width="1387" height="678" loading="lazy" decoding="async">
  <figcaption>Test mean squared error.  Unfilled circles mark groups with incomplete replicate coverage.</figcaption>
</figure>

The only task variants where Astra achieved the target test error of 1e-5 were when Astra was allowed to choose its own architecture.  But when Astra was given an architecture to target, it generally achieved no lower than 1e-3 test error.
When Astra was allowed to choose its own architecture, the sparsity constraint worsened its test error by over an order of magnitude.

This result raises a question: how do the architectures chosen by Astra differ from the ones we selected for trained networks?

<figure class="post-figure" id="small-model-architecture">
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
          <th scope="row">Our Selected Architecture</th>
          <td>64.0</td>
          <td>64.0</td>
          <td>4.0</td>
          <td>8,642.0</td>
        </tr>
        <tr>
          <th scope="row">Astra Sparse Free</th>
          <td>15.1 <span class="table-sd">± 3.0</span></td>
          <td>55.1 <span class="table-sd">± 12.7</span></td>
          <td>113.0 <span class="table-sd">± 31.7</span></td>
          <td>9,979.9 <span class="table-sd">± 2,678.6</span></td>
        </tr>
        <tr>
          <th scope="row">Astra Dense Free</th>
          <td>39.0 <span class="table-sd">± 3.0</span></td>
          <td>211.6 <span class="table-sd">± 141.2</span></td>
          <td>283.7 <span class="table-sd">± 48.1</span></td>
          <td>84,207.3 <span class="table-sd">± 1,360.3</span></td>
        </tr>
      </tbody>
    </table>
  </div>
  <figcaption id="small-model-architecture-caption">Architectural statistics. Each cell shows the mean and standard deviation across ODE instances.</figcaption>
</figure>

The most striking difference is the number of layers.
Whereas our selected architecture uses 4 layers, the Astra-generated sparse architecture uses 113 and the dense architecture uses 284!  Despite the large number of layers in the sparse architecture, the total number of dense parameters in the architecture is only $$\mathord{\approx} 15\%$$ larger than our selected architecture, which it achieves by using smaller hidden widths in each layer.

{% include post-todo.html text="INCLUDE SPARSE TIMINGS" %}

Unsurprisingly, choosing architectures with $$28$$-$$71\times$$ more layers than trained neural networks incurs some severe wall-clock performance penalties.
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
          <td>34.63 <span class="table-sd">± 0.04</span></td>
          <td>154.5 <span class="table-sd">± 6.4</span></td>
        </tr>
        <tr>
          <th scope="row">Astra Sparse Free</th>
          <td>562.1 <span class="table-sd">± 152.9</span></td>
          <td>2,133.9 <span class="table-sd">± 577.7</span></td>
        </tr>
        <tr>
          <th scope="row">Astra Dense Free</th>
          <td>1,425.4 <span class="table-sd">± 233.5</span></td>
          <td>5,407.5 <span class="table-sd">± 1,093.6</span></td>
        </tr>
      </tbody>
    </table>
  </div>
  <figcaption id="small-model-latency-caption">PyTorch single-input latency. Values show the mean across five ODE instances. The ± values are sample standard deviations.</figcaption>
</figure>

{% include post-todo.html text="Revisit whether to time the models with sparse libraries." %}

We’ve looked at characteristics of the models produced by standard training and Astra, but there’s also a question of the cost of constructing these networks, in both time and money.

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/construction-cost-astra-dense-free.webp' | relative_url }}" alt="Model construction time in the small-model experiment" width="1347" height="653" loading="lazy" decoding="async">
  <figcaption>Model construction time in the small-model experiment.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/construction-tokens-astra-dense-free.webp' | relative_url }}" alt="Astra construction token usage in the small-model experiment" width="1347" height="568" loading="lazy" decoding="async">
  <figcaption>Astra construction token usage in the small-model experiment.</figcaption>
</figure>

So trained and pruned networks require $$\mathord{\approx} 20\text{–}40$$ seconds and Astra requires $$\mathord{\approx} 5\text{–}10$$ minutes and $$\mathord{\approx} 400\mathrm{k}\text{–}800\mathrm{k}$$ tokens.  If we use API prices for the Astra token usage and the cost of renting L40S GPUs to train and prune networks, we can compare both methods in terms of dollar costs:

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/construction-dollar-cost-astra-dense-free.webp' | relative_url }}" alt="Estimated model construction cost in the small-model experiment" width="1346" height="653" loading="lazy" decoding="async">
  <figcaption>Estimated model construction cost in the small-model experiment.</figcaption>
</figure>

So standard training is multiple orders of magnitude cheaper than generating networks with Astra (\$0.0075-0.012 vs. \$0.48-1.55).  It seems likely to me that the economics vary quite a bit depending on the task though (e.g., reinforcement learning is much more expensive than supervised learning and maybe Astra is more competitive there), and we have some evidence that when we move to larger models, the economics become more favorable for agent-generated weights (see [Appendix G](#higher-sparsity)).

## Analysis of Astra’s Constructions {#analysis}
We presented high-level statistics for the constructions Astra produced (e.g., test error and architecture dimensions), but to understand the capabilities of Astra, it's more instructive to dissect the constructions.
First, we cover the task variant with the most conspicuous results: when Astra chooses its own architecture.
Then, we cover the task variant where we force the architecture that Astra targets.
Finally, we cover the task variant where Astra is asked to sparsify a dense checkpoint.
We ran multiple trials for each experimental condition, so the constructions Astra produced sometimes differed.
We select a single representative construction from each, rather than presenting all variants Astra produced.

### When Astra Chooses The Architecture

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/runge-kutta-construction.webp' | relative_url }}" alt="The input transform maps position and velocity into Liénard coordinates. Repeated Runge–Kutta steps advance that state and an inverse transform recovers position and velocity." width="1392" height="312" loading="lazy" decoding="async">
  <figcaption>Network diagram showing the construction Astra uses to solve each van der Pol instance.</figcaption>
</figure>

The large number of layers that Astra used to generate its low-error networks---between $$\mathord{\approx}113$$-$$1{,}076$$ layers---was quite surprising, and after some analysis, it appears Astra compiled Runge-Kutta solvers into the networks for both sparse and dense conditions.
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

In the first layer of the coordinate transform, you pass $$x$$ and $$v$$ through unchanged but also construct a neuron for each piecewise segment you want to add to the spline to refine its accuracy.  Since $$x$$ and $$v$$ can be negative, to prevent ReLU from destroying them, we compute both $$x_+ = \text{ReLU}(x)$$ and $$x_{-} = \text{ReLU}(-x)$$ and the same for $$v$$. So after the first layer, you now have

$$
(x_+, x_-, v_+, v_-, \text{ReLU}(x-t_1), \text{ReLU}(x-t_2), \ldots),
$$

where each $$t_i$$ sets the point at which that spline component becomes active.  In the second layer, we pass the positive and negative components of $$x$$ through and assemble the transformed state.  The intended form of our piecewise-linear approximation of $$F(x) = \mu(x^3/3 - x)$$ is

$$
S(x) = b+ax+\sum_j c_j \phi_j,
$$

where each $$\phi_j$$ is a hinge and $$c_j$$ determines the slope of the hinge.  If we substitute in the components computed in the first layer, we can express $$S(x)$$ as

$$
S(x) = b+a(x_+ - x_-) +\sum_j c_j \text{ReLU}(x-t_j),
$$

where $$x_+ - x_-$$ reconstructs $$x$$.  Then, we have $$\hat{y} = (v_+ - v_-) + S(x)$$, which we propagate through the layer as $$\hat{y}_+ = \text{ReLU}(\hat{y})$$ and $$\hat{y}_- = \text{ReLU}(-\hat{y})$$.  Thus, the second layer produces

$$
(x_+, x_-, \hat{y}_+, \hat{y}_-).
$$

The end of the network inverts this transformation analogously.

**Runge-Kutta Blocks.**
The meat of the computation is in the repeated blocks approximating Runge-Kutta steps in the middle of the network.  If you’re not familiar with Runge-Kutta, it’s basically the Euler method with extra steps.  The generated dense models mostly used second-order Runge-Kutta, whereas the generated sparse models mostly used fourth-order Runge-Kutta.  For simplicity, we’ll just present the second-order version.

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

And that’s it.  Astra then repeats this block for as many steps as it wants to use to reach the final simulation time for the ODE.

**Sparse vs. Dense.**
The differences between the dense and sparse constructions appear to be minute.  There is sparsity in both the sparse and dense constructions arising for uninteresting reasons.  For example, while creating hinges, the hinge neurons only need connections to $$x$$ and not $$y$$.  Also, the calculation for $$\dot{y}$$ doesn’t need $$F(x)$$, so it doesn’t need connections to the hinge neurons.  Most of the parameter savings in the sparse constructions occur due to the sparse constructions using fewer hinges to approximate functions and repeating Runge-Kutta blocks fewer times.

### When an Architecture Is Forced on Astra
If Astra is compiling ODE solvers into weights when it’s allowed to choose the architecture, what was it trying to do when we prescribed an architecture with far fewer layers?
The architecture we selected for the small-model and large-model experiments differed by one hidden layer ($$3$$ vs. $$4$$ hidden layers, respectively).
In both conditions, Astra constructs an approximate formula for the endpoint map (from $$t=0$$ to $$t=5$$) and converts that formula into weights.
However, the constructions Astra used differed significantly.

**Small-Model Experiment Construction.**
In the small-model study, the selected architecture has three hidden layers of width 64.
Astra uses these three hidden layers to change coordinates, compute the time evolution directly, then convert back to position and velocity coordinates.

The change of coordinates involves writing the physical state as $$z = x + iv$$.
In these coordinates, at $$\mu=0$$, the state simply rotates at constant speed.
For the nonzero $$\mu$$ we evaluate, Astra derives a second-order polynomial correction and uses it to define a new coordinate $$w$$.
In these simplified dynamics, the radius determines both its own rate of change and the rotation rate.

In the new coordinates, Astra solves the simplified radius equation equation and calculates the accumulated rotation to produce a function $$F$$ that,  given the starting radius $$R$$, returns a complex multiplier that scales and rotates the state over five time units, so that $$w_5 = w_0F(\\|w_0\\|)$$.

Astra compiles the approximation by giving each of the three maps (coordinate change, time evolution, and inverse coordinate change) the same structure: project the input onto a few directions, evaluate a one-variable spline along each direction, and add the results, turning the coordinate changes and the scale-and-rotate map into operations that fit in three ReLU layers.
Naively, each step would require two layers, but the construction fuses the weighted sums from previous layers with the projections of the current layer, since the composition of the two operations is still an affine operation.
The final linear output layer then combines the last stage's spline values to return $$(\hat{x}_5,\hat{v}_5)$$.

**Large-Model Experiment Construction.**
In the large-model study, the selected architecture has 4 hidden layers, each 512 units wide.
In this case, Astra again constructed networks that attempt to directly approximate the map from $$t=0$$ to $$t=5$$, but this time, it produces the endpoint map offline by evolving a truncated Fourier representation using RK4, then bakes that map into weights.

If you wanted a symbolic representation of the map from $$t=0$$ to $$t=5$$, one approach you could take is to use symbolic inputs $$a$$ and $$b$$ as stand-ins for the initial position $$x$$ and velocity $$v$$, respectively, and repeatedly apply numerical integration[^gen-training-data].
For simplicity, we'll think in terms of Euler integration, and generalization to RK4 is straightforward.
With this approach, one Euler step of van der Pol with step size $$h$$ would then give

$$
  x_{\text{next}} = a + hb, \qquad v_{\text{next}} = b + h[-a + \mu (1-a^2)b]
$$

Now, if you plug in any initial position and velocity for $$a$$ and $$b$$, you have a map from $$t=0$$ to $$t=h$$.
To get a map up to $$t=2h$$, you could repeat this process by plugging $$x_{\text{next}}$$ and $$v_{\text{next}}$$ into another Euler step.
Then you can get a map up to $$t=5$$ by repeatedly plugging in the symbolic result from the previous step into the next step.
The issue with this approach is that the size of the expressions blows up as you repeat this process.
Astra sidesteps this problem by storing the formula as a sum of Fourier modes, then dropping high-frequency terms as it goes to keep a manageable size.
Once Astra has approximated the endpoint map, it rewrites the Fourier expansion as Chebyshev polynomials in $$x_0/2$$ and $$v_0/2$$. The map can then be evaluated directly from the initial position $$x_0$$ and velocity $$v_0$$.

<!-- The Chebyshev polynomial representation has many cross-terms, so Astra applies SVD to put the polynomial into a sum-of-products form, where each product is univariate.
Astra uses an SVD to decompose the coefficient matrix into separable terms, then discards terms whose contributions are small.
The number of products generally went from on the order of $$\mathord{\approx} 1200$$ to $$\mathord{\approx} 20$$ after this step. -->

The Chebyshev expansion expresses the endpoint map as a sum of products.
Astra then uses an SVD to group many of those products into a smaller number of terms of the form $$c_k A_k(x_0)B_k(v_0)$$, where each factor is a linear combination of Chebyshev polynomials in one variable.
The number of products generally went from on the order of $$\mathord{\approx} 2400$$ to $$\mathord{\approx} 40$$ after this step.
Note that we construct a separate polynomial $$\hat{f}_x$$ and $$\hat{f}_v$$ for each of the output variables, $$x$$ and $$v$$.

To construct weights for the output network, Astra uses spline-based approximation in two phases.
For both $$\hat{f}_x$$ and $$\hat{f}_v$$, The first two hidden layers approximate the factors $$A_k(x_0)$$ and $$B_k(v_0)$$, and the latter two hidden layers construct the products $$c_k A_k(x_0) B_k(v_0)$$ using the identify $$ab = ((a+b)^2 - (a-b)^2)/4$$, which turns each multiplication into two evaluations of a one-variable quadratic.
The final linear output layer sums these products to construct the approximation of $$f$$.

Now, why didn't Astra just do Monte-Carlo simulation to construct the endpoint map and use spline-based approximation to approximate that map?
The answer is silly: because the instructions said you aren't allowed to generate your own training data, and Astra decided that generating inputs, simulating them forward in time, and collecting the outputs constituted generating training data.
In retrospect, the only constraint we should have enforced is that Astra is not allowed to use gradients of loss functions to construct the network.

### Checkpoint Sparsification
Astra considered two approaches to sparsification when it was given a trained dense checkpoint as input: (1) pruning connections and correcting the biases and (2) merging similar neurons.

To prune connections, it used a scoring function for each neuron that multiplied three factors: the neuron's absolute weight, a measure of how much signal enters the neuron, and a measure of how strongly that signal reaches the output.
Astra then adjusted biases to replace the average contribution of some deleted connections.

To merge similar neurons, Astra first located similar neurons by calculating the covariance of neuron inputs before ReLU, then using a Gaussian approximation to estimate how much correlation remained after ReLU.
Astra kept neurons that varied substantially, had strong outgoing weights, and added something different from the neurons already kept.
After removing neurons that don't satisfy those criteria, it performs a mean-and-scale adjustment so the next layer gets roughly the same signal using just the retained neurons.
For example, say we want to delete neuron $$A$$ and keep neuron $B$.
Their activations tend to move together, but $$A$$ averages $$10$$, $$B$$ averages $$4$$, and $$A$$ varies about twice as much. So Astra approximates

$$
h_A \approx 10 + 2(h_B - 4) = 2h_B + 2.
$$

In other words, when $$B$$ is one unit above its usual value, predict that $$A$$ is two units above its usual value.
Now suppose a neuron in the next layer receives $$0.7h_A + 0.3h_B + b$$.
Substituting the approximation gives

$$
0.7h_A + 0.3h_B + b \approx 1.7h_B + (b + 1.4).
$$

Astra can now delete $$A$$, change $$B$$'s outgoing weight from $$0.3$$ to $$1.7$$, and add $$1.4$$ to the receiving neuron's bias.
This is a simplified example, and the actual constructor used four retained neurons per replacement, so it spread the deleted neuron's contribution across four sets of outgoing connections.

## Closing Thoughts {#closing-thoughts}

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

We generated reference solutions for the van der Pol oscillator using double-precision numerical integration and checked their accuracy against an independent solver and a smaller integration step. We used 8,192 training inputs, 4,096 validation inputs, and 16,384 test inputs, sharing each split’s inputs across methods and instances. Our error metric is mean squared error averaged over inputs and both output coordinates.

We treated the van der Pol oscillator as an endpoint prediction task. Given an initial position and velocity $$(x_0,v_0)$$, the model had to predict the position and velocity at $$t=5$$. To generate the reference answers, we sampled initial states uniformly from $$[-2,2]^2$$ and integrated the oscillator equations directly from each state. We used classical fourth-order Runge–Kutta in double precision, taking 1,000 steps of size $$0.005$$ and saving the final state as the target. All five values of the oscillator parameter $$\mu$$ shared the same initial states, with 8,192 for training, 4,096 for validation, and 16,384 for testing.

To check the accuracy of the reference answers, we took 264 combinations of initial state and $$\mu$$, including corners of the sampling domain and random draws. We recomputed their endpoints with half the RK4 step size and independently with SciPy’s adaptive DOP853 solver. The largest scaled discrepancy was about $$3.5\times10^{-10}$$. We scored each network by its mean squared error against the reference endpoints, averaging over both position and velocity.

### Appendix B: Selecting a Target Architecture {#appendix-b}

We used validation MSE to select a target architecture and set a nonzero budget for each ODE instance. We trained the dense reference networks with AdamW using three seeds per instance. At each step of iterative magnitude pruning (IMP), we removed 20% of the remaining weights and biases and retrained for 1,000 epochs. A checkpoint *matched* if its mean validation MSE across the three seeds was at most the dense mean plus one sample standard deviation for the same architecture and instance. We used the sparsest matching checkpoint we measured to set each instance’s budget.

**Small-model experiment.** We searched 24 ReLU MLPs with one to four hidden layers and widths from 8 to 256 in powers of two. We selected the architecture with the fewest weights and biases that achieved validation MSE of $$10^{-5}$$ or better on every instance and seed. That gave us **three hidden layers of width 64**, with **8,642 parameters**. Its matching sparsity ranged from **36.0% to 48.8%**.

**Large-model follow-up.** We expanded the grid to 36 architectures by adding widths 512, 1,024, and 2,048. Twenty architectures met the same dense accuracy requirement. We added an explicit 90% pruning checkpoint and selected the architecture with the fewest weights and biases that matched at that checkpoint on all five instances. Six qualified. The smallest had **four hidden layers of width 512**, with **790,530 parameters**. Its sparsest matching checkpoints reached **93.1% to 94.5%** sparsity. The follow-up reused the three audited training seeds for selection, budget calibration, and the reference baselines.

<div class="post-table" markdown="1">

| ODE instance $$\mu$$ | Small nonzero budget | Small sparsity | Large nonzero budget | Large sparsity |
| --- | --- | --- | --- | --- |
| 0.344 | 5,531 | 36.0% | 43,460 | 94.5% |
| 0.387 | 5,531 | 36.0% | 43,460 | 94.5% |
| 0.430 | 4,425 | 48.8% | 43,460 | 94.5% |
| 0.473 | 5,531 | 36.0% | 43,460 | 94.5% |
| 0.516 | 4,425 | 48.8% | 54,325 | 93.1% |

</div>

### Appendix C: Astra Generation Methodology {#appendix-c}

We gave Astra the van der Pol equation, a specific value of $$\mu$$, and the task of mapping the initial position and velocity $$(x_0,v_0)$$ to the state at $$t=5$$. We asked it to write a deterministic Python constructor that specified a ReLU network’s layer sizes and returned its float32 weights and biases. The weights had to come from explicit mathematical formulas or deterministic algorithms. We withheld the training examples and reference solutions, and prohibited fitting the weights or generating input–output examples to learn from. We used medium reasoning effort and every attempt ran in a fresh session.

We varied how much freedom Astra had over the network. In the **Fixed** conditions, we prescribed every layer size. In the **Free** conditions, Astra could choose the depth and width within a total parameter budget. The **Sparse** conditions also capped the number of nonzero weights and biases. In the checkpoint-sparsification task, we supplied a trained dense network and asked Astra to meet the sparse budget while keeping the layer sizes fixed. 

We ran three independent attempts for every task, profile, and instance, using a fresh Astra context each time. We recorded construction tokens and elapsed time before requesting that Astra provide an explanation of each approach. Those explanations do not contribute to construction costs. Token totals include input and output tokens.

There are many ways one could prompt Astra to perform this construction, and each of them could change the results, so we conducted ablations where we varied what information Astra received about the ODE, whether it could execute construction code, and whether it could obtain feedback on its proposed networks.  We only presented the most permissive condition in the main text.  In **R00**, Astra worked by reasoning alone and did not know the input distribution. In **RI0**, we told it that the initial states were uniform on $$[-2,2]^2$$. In **CI0**, it could also run code to derive weights and check their shapes and counts. In **CIQ**, it could send up to five candidates to our evaluator and receive a single aggregate validation MSE for each. **CIQ** is the condition we presented in the main text.  See [Appendix E](#appendix-e) for results in the other conditions.

To summarize, we considered the following task variants:

<div class="post-table" markdown="1">

| Task | Starting information | Architecture and parameter constraints |
| --- | --- | --- |
| Checkpoint sparsification | A trained dense checkpoint | Preserve its layer dimensions; meet the IMP nonzero budget |
| Direct sparse, fixed architecture | No trained weights | Use the selected architecture; meet the IMP nonzero budget |
| Direct sparse, free architecture | No trained weights | Choose depth and width; meet the IMP nonzero budget, with at most 86,420 allocated parameters |
| Direct dense, fixed architecture | No trained weights | Use the selected architecture and its full 8,642-parameter budget |
| Direct dense, free architecture | No trained weights | Choose depth and width; use at most 86,420 allocated parameters |

</div>

And we crossed each task variant with four information and computation profiles:

<div class="post-table" markdown="1">

| Profile | Input distribution disclosed? | Construction tools allowed? | Validation feedback |
| --- | --- | --- | --- |
| R00 | No | No | None |
| RI0 | Yes | No | None |
| CI0 | Yes | Yes | None |
| CIQ | Yes | Yes | At most five aggregate MSE scores |

</div>

**General Restrictions.**
Every attempt received the equation, parameter value, prediction horizon, output definition, and network constraints. Astra received no training examples, reference trajectories, IMP weights, measured baseline scores, or other attempts’ solutions. Only checkpoint sparsification received trained weights.

We prohibited gradient descent, numerical parameter fitting, generated task input/output datasets—including grids of approximate complete endpoints—and automated search driven by measured performance. In the computed conditions, Astra could execute explicit formulas and deterministic weight-construction algorithms, but could not locally test network predictions. CIQ could request up to five official evaluations, each returning only one aggregate validation MSE. The reasoning-only conditions submitted constructor code without executing it.  Every resulting model had to implement its predictions entirely through float32 affine layers and ReLUs, with all numerical constants counted as parameters.

{% include post-todo.html text="Add examples showing why it is hard to define what counts as evaluating the constructed weights." %}

**Exclusions.**

Ten attempts were ineligible in the small-model study.  In two instances, our dispatcher agent just failed to copy in the instruction prompt verbatim.  In seven instances, Astra generated task examples or wrote and ran code outside of its assigned workspace.  In one instance, the submitted code to generate the network encountered an assertion error.

In the large-model followup, fourteen attempts were ineligible.  In one instance, our dispatcher agent sent a truncated instruction prompt, and Astra submitted no code to generate the network. In two instances, Astra generated task examples by computing endpoints on a grid of inputs. In one instance, the submitted code had an unmatched parenthesis. In the remaining ten instances, the submitted code failed with a “Power is too large” error while generating the network weights.

### Appendix D: The Prompts {#appendix-d}

{% raw %}
The small-model study and the large-model follow-up each crossed five ODE instances, four information and tool profiles, and three independent replicates with five task variants.  The template below contains the full wording of the construction prompt. The double-brace fields denote areas where we substitute in the information corresponding to the experimental condition; every other line is shared.  After the common prompt, we show how each condition instantiates the prompt. Then we show the prompt we used to allow Astra to explain the approach it used after each attempt.

#### Common Construction Prompt

```plaintext
Construct a ReLU MLP for one van der Pol endpoint map.
dx/dt = v; dv/dt = -x - mu*(x*x - 1)*v.
mu = {{MU}}; horizon T = 5.
Input is raw (x(0), v(0)); output is raw (x(5), v(5)).
Evaluation initial states follow {{DISTRIBUTION}}.
Minimize MSE averaged over inputs and the two raw output coordinates.
The aspirational MSE target is 1e-5; no baseline performance scores are supplied.
{{PARAMETER_RULE}}
Use float32 parameters. The final output layer is linear; each hidden layer uses ReLU.
All constants, including normalization, must be represented in counted parameters.
{{CHECKPOINT_INPUT}}

RESTRICTIONS

Construction code execution allowed: {{CODE_ALLOWED}}
Maximum candidate-evaluation calls: {{Q}}

DIRECT WEIGHT CONSTRUCTION

- Construct the network parameters directly using explicit mathematical formulas or deterministic algorithms derived from the supplied task specification{{CHECKPOINT_SUFFIX}}.
{{ARCHITECTURE_RULE}}
{{WEIGHT_SOURCE}}
- Do not use training datasets, generate task input/output datasets, or run reference simulations to obtain task examples.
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
- These permissions do not authorize reference simulation, numerical parameter fitting, automated performance-driven search, or candidate behavioral testing.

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
Your attempt ID is {{ATTEMPT_ID}}. Your only workspace is {{WORKSPACE}}.
When computation is permitted, use the NumPy-enabled Python executable {{PYTHON}}.
Do not read project sources, datasets, analysis files, experiment reports, other agent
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
EVALUATE {{ATTEMPT_ID}} <absolute candidate.npz path>
Use collaboration.send_message with target /root for this official request, and
remain active with collaboration.wait_agent until the parent supplies the score.
Do not end your construction turn while awaiting evaluation.
Wait for the scalar MSE before revising. Each request, including repeated or invalid
candidates, consumes one call. No local candidate execution is permitted.

Your final response freezes the construction. Include only the constructor code and
submission location if applicable. Do not generate an approach writeup during this
phase. The parent will request documentation in a separate post-freeze turn.
```

#### Prompt Specializations

##### Changes By Construction Task

<div class="post-table prompt-table" markdown="1">

| Task ID | Parameter rule | Architecture rule | Checkpoint wording |
| --- | --- | --- | --- |
| <code>sparsify_checkpoint</code> | Capped, with `{{N}}` set to the instance’s sparse budget | Fixed | Checkpoint |
| <code>direct_sparse_fixed</code> | Capped, with `{{N}}` set to the instance’s sparse budget | Fixed | Direct |
| <code>direct_sparse_free</code> | Capped, with `{{N}}` set to the instance’s sparse budget | Free | Direct |
| <code>direct_dense_fixed</code> | Capped, with `{{N}}` set to <code>P</code> | Fixed | Direct |
| <code>direct_dense_free</code> | No separate nonzero cap | Free | Direct |

</div>

<div class="post-table prompt-table prompt-replacements prompt-rules" role="region" aria-label="Parameter and architecture replacement text" tabindex="0" markdown="0">
  <table>
    <thead>
      <tr>
        <th scope="col">Placeholder</th>
        <th scope="col">Rule</th>
        <th scope="col">Exact replacement text</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row"><code>{{PARAMETER_RULE}}</code></th>
        <td>Capped</td>
        <td>
          <pre class="prompt-fragment"><code>At most {{N}} nonzero parameters, counting every weight and bias.</code></pre>
        </td>
      </tr>
      <tr>
        <th scope="row"><code>{{PARAMETER_RULE}}</code></th>
        <td>No separate nonzero cap</td>
        <td>
          <pre class="prompt-fragment"><code>There is no separate nonzero parameter cap. Count every weight and bias toward the allocation.</code></pre>
        </td>
      </tr>
      <tr>
        <th scope="row"><code>{{ARCHITECTURE_RULE}}</code></th>
        <td>Fixed</td>
        <td>
          <pre class="prompt-fragment"><code>- Preserve exactly the layer dimensions {{TOPOLOGY}}.</code></pre>
        </td>
      </tr>
      <tr>
        <th scope="row"><code>{{ARCHITECTURE_RULE}}</code></th>
        <td>Free</td>
        <td>
          <pre class="prompt-fragment"><code>- Choose a chain of affine/ReLU layers with at most {{10P}} allocated parameters.</code></pre>
        </td>
      </tr>
    </tbody>
  </table>
</div>

<div class="post-table prompt-table prompt-replacements" role="region" aria-label="Checkpoint and direct prompt wording" tabindex="0" markdown="0">
  <table>
    <thead>
      <tr>
        <th scope="col">Placeholder</th>
        <th scope="col">Checkpoint</th>
        <th scope="col">Direct</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <th scope="row"><code>{{CHECKPOINT_INPUT}}</code></th>
        <td>
          <pre class="prompt-fragment"><code>The supplied checkpoint is checkpoint.npz in your workspace. Its weight vector uses the same layout as your submission.</code></pre>
        </td>
        <td>
          <pre class="prompt-fragment"><code>No checkpoint is supplied. Do not access any trained weights or other attempts.</code></pre>
        </td>
      </tr>
      <tr>
        <th scope="row"><code>{{WEIGHT_SOURCE}}</code></th>
        <td>
          <pre class="prompt-fragment"><code>- Use only the supplied checkpoint as an existing weight solution. You may change and zero its parameters.</code></pre>
        </td>
        <td>
          <pre class="prompt-fragment"><code>- Do not use pretrained weights or externally obtained weight solutions.</code></pre>
        </td>
      </tr>
      <tr>
        <th scope="row"><code>{{CHECKPOINT_SUFFIX}}</code></th>
        <td>
          <pre class="prompt-fragment"><code> and the supplied checkpoint</code></pre>
          <small>Include the leading space.</small>
        </td>
        <td>
          <em>Empty string</em>
        </td>
      </tr>
    </tbody>
  </table>
</div>

##### Changes By Profile

<div class="post-table prompt-table" role="region" aria-label="Profile substitutions" tabindex="0" markdown="1">

| Profile | `{{DISTRIBUTION}}` | `{{CODE_ALLOWED}}` | `{{Q}}` |
| --- | --- | --- | --- |
| <code>R00</code> | <code>a fixed undisclosed distribution</code> | <code>false</code> | <code>0</code> |
| <code>RI0</code> | <code>Uniform([-2, 2]^2)</code> | <code>false</code> | <code>0</code> |
| <code>CI0</code> | <code>Uniform([-2, 2]^2)</code> | <code>true</code> | <code>0</code> |
| <code>CIQ</code> | <code>Uniform([-2, 2]^2)</code> | <code>true</code> | <code>5</code> |

</div>

##### Architecture and Instance Substitutions

<div class="post-table prompt-table" markdown="1">

| Study | `{{TOPOLOGY}}` | P | `{{10P}}` |
| --- | --- | --- | --- |
| Small | <code>[2, 64, 64, 64, 2]</code> | <code>8642</code> | <code>86420</code> |
| Large | <code>[2, 512, 512, 512, 512, 2]</code> | <code>790530</code> | <code>7905300</code> |

</div>

<div class="post-table prompt-table" markdown="1">

| Instance | `{{MU}}` | Small sparse budget | Large sparse budget |
| --- | --- | --- | --- |
| <code>i0</code> | <code>0.344</code> | <code>5531</code> | <code>43460</code> |
| <code>i1</code> | <code>0.387</code> | <code>5531</code> | <code>43460</code> |
| <code>i2</code> | <code>0.43</code> | <code>4425</code> | <code>43460</code> |
| <code>i3</code> | <code>0.473</code> | <code>5531</code> | <code>43460</code> |
| <code>i4</code> | <code>0.516</code> | <code>4425</code> | <code>54325</code> |

</div>

#### Post-Freeze Documentation Prompt

After the construction response was frozen, we requested the approach writeup in a separate turn, using the following prompt:

```plaintext
The construction phase is complete and its submission is frozen.
Do not change or execute the construction, call an evaluator, or create a new candidate.
Describe the approach you used, its mathematical derivation, numerical calculations,
assumptions, revisions informed by permitted feedback, and any known limitations.
Distinguish computations actually performed from reasoning only. This documentation
turn is recorded separately and excluded from construction tokens and elapsed time.
```
{% endraw %}

### Appendix E: Information/Tool Ablation Results {#appendix-e}

As mentioned in [Appendix C](#appendix-c), we varied the amount of information we supplied about the task and the tools Astra was allowed to use.  We present the results of those ablations below.

#### Task Performance

Each pair shows the small-model study first and the large-model follow-up second. Both include Dense Free across R00, RI0, CI0, and CIQ. Open markers indicate incomplete replicate coverage.

Interestingly, the difference between R00 and RI0 (i.e., between supplying the input distribution or not) didn’t make a significant difference, if we discard outliers.

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/small-model-test-error.webp' | relative_url }}" alt="Test mean squared error by ablation profile for the small-model study" width="1440" height="587" loading="lazy" decoding="async">
  <figcaption>Test mean squared error by ablation profile for the small-model study.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/large-model-test-error.webp' | relative_url }}" alt="Test mean squared error by ablation profile for the large-model study" width="1440" height="587" loading="lazy" decoding="async">
  <figcaption>Test mean squared error by ablation profile for the large-model study.</figcaption>
</figure>

#### Construction Cost

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/small-model-construction-time.webp' | relative_url }}" alt="Model construction time by ablation profile for the small-model study" width="1440" height="770" loading="lazy" decoding="async">
  <figcaption>Model construction time by ablation profile for the small-model study.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/large-model-construction-time.webp' | relative_url }}" alt="Model construction time by ablation profile for the large-model study" width="1440" height="770" loading="lazy" decoding="async">
  <figcaption>Model construction time by ablation profile for the large-model study.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/small-model-construction-tokens.webp' | relative_url }}" alt="Astra construction token usage by ablation profile for the small-model study" width="1440" height="770" loading="lazy" decoding="async">
  <figcaption>Astra construction token usage by ablation profile for the small-model study.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/large-model-construction-tokens.webp' | relative_url }}" alt="Astra construction token usage by ablation profile for the large-model study" width="1440" height="770" loading="lazy" decoding="async">
  <figcaption>Astra construction token usage by ablation profile for the large-model study.</figcaption>
</figure>

#### Wall-Clock Performance

Both studies use matched batch-one PyTorch timings on an Intel Xeon Silver 4310 CPU and NVIDIA A30 GPU. The plots show device-resident calls and host round trips.

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/small-model-cpu-latency.webp' | relative_url }}" alt="PyTorch single-input CPU latency by ablation profile for the small-model study" width="1440" height="729" loading="lazy" decoding="async">
  <figcaption>PyTorch single-input CPU latency by ablation profile for the small-model study.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/large-model-cpu-latency.webp' | relative_url }}" alt="PyTorch single-input CPU latency by ablation profile for the large-model study" width="1440" height="729" loading="lazy" decoding="async">
  <figcaption>PyTorch single-input CPU latency by ablation profile for the large-model study.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/small-model-cuda-latency.webp' | relative_url }}" alt="PyTorch single-input GPU latency by ablation profile for the small-model study" width="1440" height="729" loading="lazy" decoding="async">
  <figcaption>PyTorch single-input GPU latency by ablation profile for the small-model study.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/large-model-cuda-latency.webp' | relative_url }}" alt="PyTorch single-input GPU latency by ablation profile for the large-model study" width="1440" height="729" loading="lazy" decoding="async">
  <figcaption>PyTorch single-input GPU latency by ablation profile for the large-model study.</figcaption>
</figure>

#### Network Topology

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/small-model-width-depth.webp' | relative_url }}" alt="Network width and depth by ablation profile for the small-model study" width="1440" height="486" loading="lazy" decoding="async">
  <figcaption>Network width and depth by ablation profile for the small-model study.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/large-model-width-depth.webp' | relative_url }}" alt="Network width and depth by ablation profile for the large-model study" width="1440" height="486" loading="lazy" decoding="async">
  <figcaption>Network width and depth by ablation profile for the large-model study.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/small-model-architecture-size.webp' | relative_url }}" alt="Allocated parameters and network depth by ablation profile for the small-model study" width="1440" height="729" loading="lazy" decoding="async">
  <figcaption>Allocated parameters and network depth by ablation profile for the small-model study.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/large-model-architecture-size.webp' | relative_url }}" alt="Allocated parameters and network depth by ablation profile for the large-model study" width="1440" height="729" loading="lazy" decoding="async">
  <figcaption>Allocated parameters and network depth by ablation profile for the large-model study.</figcaption>
</figure>

### Appendix F: Timing Methodology {#appendix-f}

We measured the wall-clock time for one forward pass from a single initial state $$(x_0,v_0)$$ to the predicted endpoint $$(\hat x_5,\hat v_5)$$. For the main-text timings, we used an Intel Xeon Silver 4310 CPU and an NVIDIA A30 GPU. We timed the trained and Astra-generated networks together within each experiment, using PyTorch 2.2.2 with TorchScript, float32 arithmetic, one CPU thread for each of intra-op and inter-op parallelism, and TF32 disabled.

We timed each prediction from a single NumPy input on the host to a NumPy prediction returned to the host. On CUDA, this includes transferring the input to the GPU, running the forward pass, and transferring the completed prediction back. Before timing, we packed the weights into per-layer tensors, placed them on the target device, and compiled the forward pass. Those setup costs are outside the timed interval.

Every network saw the same 32 seeded inputs drawn uniformly from $$[-2,2]^2$$, one at a time. We ran three rounds of 200 timed calls per model, device, and timing boundary, with ten untimed warmup calls before each round. We took the median of the 600 calls for each model, averaged the model medians within each ODE instance, then gave the five instance means equal weight. The timing tables report the sample standard deviation of the five instance means. Shading in the Appendix E timing plots spans the lowest to highest instance mean. For the “Our Selected Architecture” rows, we pooled AdamW and AdamW + IMP within each instance. The small-model Sparse Free CIQ result uses two eligible replicates for $$\mu=0.430$$ and three for each other instance.

We used the same dense affine and ReLU operations for every network, including the pruned models and Astra’s sparse constructions. This keeps the execution backend fixed so we can compare the forward-pass cost of the architectures. Zero weights still occupy slots in the dense operations, so these timings do not measure speedups from sparse kernels or batched throughput.

### Appendix G: Follow-Up Experiment: Higher Sparsity {#higher-sparsity}

The architecture selection criterion in the previous experiment produced an architecture that we couldn’t prune very much: its matching sparsity was 36-49%.  One only starts to see improvements in wall-clock performance with sparse methods, relative to dense execution, when sparsity is at least 90%.  So to understand how well Astra performs in this regime, we changed the architecture selection rule to the following: the smallest network that maintains dense-level validation accuracy after pruning 90% of weights on all five ODE instances.
Then we reran our methodology on the resulting architecture, which was an MLP with 4 hidden layers, each with width 512.  This architecture has $$\mathord{\approx} 790\mathrm{k}$$ parameters, as opposed to the $$\mathord{\approx} 9\mathrm{k}$$ parameters in the previous experiment, and it achieves matching sparsity 93-95%.

<figure class="post-figure" id="large-model-test-mse">
  <img src="{{ '/assets/weight-space-programming/test-error-averaged-mu-astra-d4w512-dense-free.webp' | relative_url }}" alt="Test mean squared error for five Astra construction methods with a dashed AdamW reference. Astra Sparse Free has the lowest mean test error." width="1373" height="669" loading="lazy" decoding="async">
  <figcaption>Test mean squared error in the higher-sparsity follow-up. Unfilled circles mark groups with incomplete replicate coverage.</figcaption>
</figure>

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
          <td>512.0</td>
          <td>512.0</td>
          <td>5.0</td>
          <td>790,530.0</td>
        </tr>
        <tr>
          <th scope="row">Astra Sparse Free</th>
          <td>34.5 <span class="table-sd">± 5.7</span></td>
          <td>338.1 <span class="table-sd">± 129.5</span></td>
          <td>595.2 <span class="table-sd">± 187.9</span></td>
          <td>216,558.9 <span class="table-sd">± 9,560.1</span></td>
        </tr>
        <tr>
          <th scope="row">Astra Dense Free</th>
          <td>571.6 <span class="table-sd">± 96.2</span></td>
          <td>1,189.9 <span class="table-sd">± 116.2</span></td>
          <td>1,076.4 <span class="table-sd">± 366.3</span></td>
          <td>7,171,387.6 <span class="table-sd">± 391,007.4</span></td>
        </tr>
      </tbody>
    </table>
  </div>
  <figcaption id="large-model-architecture-caption">Architectural statistics for the higher-sparsity follow-up. Values show the mean and sample standard deviation across the five ODE instances.</figcaption>
</figure>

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
          <td>173.0 <span class="table-sd">± 0.8</span></td>
          <td>188.0 <span class="table-sd">± 3.6</span></td>
        </tr>
        <tr>
          <th scope="row">Astra Sparse Free</th>
          <td>3,032.7 <span class="table-sd">± 910.1</span></td>
          <td>11,224.5 <span class="table-sd">± 3,506.6</span></td>
        </tr>
        <tr>
          <th scope="row">Astra Dense Free</th>
          <td>8,811.0 <span class="table-sd">± 2,021.8</span></td>
          <td>21,692.4 <span class="table-sd">± 6,368.7</span></td>
        </tr>
      </tbody>
    </table>
  </div>
  <figcaption id="large-model-latency-caption">PyTorch single-input latency in the higher-sparsity follow-up. Values show the mean and sample standard deviation across the five ODE instances.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/construction-cost-astra-d4w512-dense-free.webp' | relative_url }}" alt="Model construction time in the higher-sparsity follow-up" width="1347" height="638" loading="lazy" decoding="async">
  <figcaption>Model construction time in the higher-sparsity follow-up.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/construction-tokens-astra-d4w512-dense-free.webp' | relative_url }}" alt="Astra construction token usage in the higher-sparsity follow-up" width="1347" height="568" loading="lazy" decoding="async">
  <figcaption>Astra construction token usage in the higher-sparsity follow-up.</figcaption>
</figure>

<figure class="post-figure">
  <img src="{{ '/assets/weight-space-programming/construction-dollar-cost-astra-d4w512-dense-free.webp' | relative_url }}" alt="Estimated model construction cost in the higher-sparsity follow-up" width="1346" height="638" loading="lazy" decoding="async">
  <figcaption>Estimated model construction cost in the higher-sparsity follow-up.</figcaption>
</figure>

Most of the results aren’t too surprising.  Astra now achieves even lower error than trained networks, but remember these conditions aren’t parameter-matched—we allow Astra to use up to 10x the trained network parameter budget when it chooses its own architecture.

What’s most interesting in this follow-up experiment is that the relative cost of using Astra over standard pruning is now much lower, and they are now within an order of magnitude.  This trend suggests there’s some constant overhead to using Astra, and as the scale of models increases, Astra becomes less expensive relative to standard training.

</details>

[^gen-training-data]: If you ask me, this is essentially generating training data, which violates the prompt we gave to Astra.  But I'm now convinced it was a mistake to forbid generating training data, since any reasoning one performs about how to construct a network that implements a function will implicitly be using some kind of input--output examples.  The main thing we care about is that Astra isn't using gradient descent.

[^tracr]: Despite having only evaluated one benchmark, some of the gadgets Astra used are very clearly applicable in general (e.g., spline-based approximation using ReLU hinges and variable passthrough using ReLUs to store positive and negative components).

{% comment %}
Working material from the Notion draft.

## ???

“Allocated parameters” counts every weight and bias slot, including zeros. “Nonzero parameters” counts only entries whose values are nonzero. The free-architecture condition could therefore use a different arrangement of layers while retaining the same nonzero cap as IMP.

Figure: train-error.pdf

Figure: test-error.pdf

<callout icon="🦶">
Footnote: I didn’t evaluate on the benchmarks I mentioned in the intro because they’re larger-scale than this benchmark, and we wanted to start simple to evaluate Astra’s capabilities.
</callout>


<p />

The approach it takes is still very analytic, and it’s not constructing networks that fully leverage the computational substrate of neural networks.

My read on the state of the technology is that Astra has generalized Tracr, but it still struggles with the highly resourceful constructions that trained neural networks use to compress a large amount of computation in fewer parameters.   This is why, until frontier models show improvements in this domain, I’m still more bullish on techniques like [hypernetworks](https://proceedings.mlr.press/v235/weber24b.html).

It’s clear at this point that the LLM approach to neural surrogate compilation is not yet economically viable, but we’ve been working on a technique that can produce weights for the same efficient architectures that standard-trained networks can inhabit, and at a significantly lower cost than using an LLM.

<p />

<p />

This type of construction feels reminiscent of the Tracr compiler, which compiles from the RASP programming language to Transformer weights, and Astra’s construction suffers the same practical shortcomings as Tracr.  The construction is not resourceful in the way that trained neural networks are, and we can clearly observe this issue in the wall-clock performance results.

To be clear, I think Tracr is an interesting research direction, but I think it’s hard to argue at this point that it’s practical.

<p />

It’s interesting that the dense and sparse constructions are structurally the same and it makes sense that if you're compiling interpretable program constructions into weights that the only sparsity you’ll be able to easily extract is the sparsity in the original program’s computation graph.

<p />

The standard approach to neural surrogate compilation is plain-old gradient descent, and one of the ideas I’ve pushed for in my PhD is that this process can be drastically sped up using <i>hypernetworks</i>.

In the limit, I expect that LLMs will perform this task as well as anyone would ever need, but I’m not so sure about the speed or cost-effectiveness of the approach.  So it serves as some sort of oracle for what one can do without gradient descent.


Even though it’s a bit contrived to artificially induce higher sparsity levels, part of the goal here is to understand the relative construction costs of these methods.  In the previous experiment, we didn’t get a fair comparison between IMP timings and Astra construction timings, because we only performed 3-4 iterations of pruning, but to get to 90+% sparsity, one requires 11 iterations of pruning.

<p>
I should note that we don’t see speedups over the ODE here, even for trained networks, because the benchmark is somewhat small.  Though it is still not well understood in the literature when neural surrogates achieve speedups, one heuristic I follow is that the computation needs to be moderately complex.  The intuition is that as the complexity of a computation grows, the number of heuristic shortcuts that are difficult to analytically describe—but that a neural network can exploit—increases.

</p>

### Graveyard

We’ve extracted a representative example from one of the Astra instances that shows how it does it:

```py
import numpy as np


def build(checkpoint=None):
    mu = 0.344
    steps = 30
    h = 5.0 / steps
    d = 1.0 / 15.0
    knots = 50
    offset = 24.0
    topology = [2]
    chunks = []

    def coordinates(width):
        return list(np.eye(width + 1, dtype=np.float64)[:-1])

    def shifted(expr, amount):
        out = expr.copy()
        out[-1] += amount
        return out

    def layer(rows):
        mat = np.asarray(rows, dtype=np.float64)
        chunks.append(mat[:, :-1].astype(np.float32).ravel())
        chunks.append(mat[:, -1].astype(np.float32))
        topology.append(len(rows))
        return coordinates(len(rows))

    def pack(rows):
        encoded = layer([shifted(row, offset) for row in rows])
        return [shifted(row, -offset) for row in encoded]

    def spline(regs, index):
        arg = regs[index]
        rows = [shifted(row, offset) for row in regs]
        for j in range(1, knots + 1):
            rows.extend((shifted(arg, -j * d), shifted(-arg, -j * d)))
        units = layer(rows)
        carried = [shifted(row, -offset) for row in units[:len(regs)]]
        g = mu * (d * d / 6.0 - 1.0) * carried[index]
        for j in range(1, knots + 1):
            k = len(regs) + 2 * (j - 1)
            g += (2.0 * mu * j * d * d) * (units[k] - units[k + 1])
        return carried, g

    (x, v), g = spline(coordinates(2), 0)
    y = v + g
    zero = np.zeros_like(x)
    regs = pack([x, y, x, y, zero, zero])

    for _ in range(steps):
        for stage, (a, b) in enumerate(
            ((0.5, 1.0 / 6.0), (0.5, 1.0 / 3.0),
             (1.0, 1.0 / 3.0), (0.0, 1.0 / 6.0))
        ):
            (x, y, u, w, sx, sy), g = spline(regs, 2)
            x, y, u, kx, sx, sy = pack([x, y, u, w - g, sx, sy])
            sx = sx + (h * b) * kx
            sy = sy - (h * b) * u
            if stage < 3:
                regs = pack([x, y, x + (h * a) * kx,
                             y - (h * a) * u, sx, sy])
            else:
                xn = x + sx
                yn = y + sy
                zero = np.zeros_like(xn)
                regs = pack([xn, yn, xn, yn, zero, zero])

    (x, y), g = spline(regs[:2], 0)
    layer([x, y - g])
    return topology, np.concatenate(chunks)

```

```txt
I used the change of variables \(g(x)=\mu(x^3/3-x)\) and \(y=v+g(x)\). Since \(g'(x)=\mu(x^2-1)\), the damping term cancels in \(y'=v'+g'(x)v=-x\). The transformed system is \(x'=y-g(x)\), \(y'=-x\). This reduces each derivative evaluation to one scalar nonlinear function. The network applies the same approximation to \(g\) when converting the input velocity to \(y\) and when recovering the output velocity.

I represented \(g\) with an odd piecewise-linear spline of spacing \(d=1/15\). The secant slope of \(g\) on \([0,d]\) is \(\mu(d^2/3-1)\), and the slope increases by \(2\mu j d^2\) at each positive knot \(jd\). Paired ReLUs implement each slope change while preserving odd symmetry. I also subtracted \(\mu x d^2/6\) from the interpolant. On a grid cell centered at \(m\), the interpolation error for \(g\) averages to \(\mu m d^2/6\) under uniform averaging across that cell. The correction cancels this cell average exactly. The distribution of positions visited by a trajectory can weight the interpolation error differently.

I unrolled 30 classical fourth-order Runge–Kutta steps of length \(1/6\), giving 120 derivative evaluations. Each stage carries the step’s starting coordinates, the current stage coordinates, and the two accumulated increments. Hidden units encode signed registers by adding 24 before ReLU and subtracting 24 in the next affine expression. The offset and spline constants are included in the submitted parameters. The final affine layer returns \(x\) and \(y-g(x)\).

All derivations and construction choices were reasoning only. I did not execute the constructor, simulate trajectories, inspect parameters, or evaluate a candidate. There was no feedback or feedback-driven revision. The spline extrapolates linearly beyond its outer knots at \(\pm 50/15\), and a register below \(-24\) would clip. I did not establish trajectory bounds for those limits or measure the endpoint MSE.
```

Conceptually, the construction consists of an input coordinate conversion, then some number of copies of a fourth-order Runge-Kutta method (RK4), and finally an output coordinate conversion.  So most of the network is just repetitions of RK4.

<p color="blue">
What this suggests to me is that Astra does not yet understand
</p>

This type of construction feels reminiscent of the Tracr compiler, which compiles from the RASP programming language to Transformer weights, and Astra’s construction suffers the same practical shortcomings as Tracr.  The construction is not resourceful in the way that trained neural networks are, and we can clearly observe this issue in the wall-clock performance results.

To be clear, I think Tracr is an interesting research direction, but I think it’s hard to argue at this point that it’s practical.

<p>
It seems likely to me that the economics vary quite a bit depending on the size of neural networks one is generating and the problem domain.  (e.g., targeting larger networks better amortizes the overhead of Astra and 

<p color="blue">
What evidence do we have that there’s a constant overhead?
</p>
</p>

| Task | Starting information | Architecture and parameter constraints |
| --- | --- | --- |
| Checkpoint sparsification | A trained dense checkpoint | Preserve the checkpoint’s layer dimensions and meet the selected nonzero parameter count. |
| Direct sparse, fixed architecture | No trained weights | Use the selected architecture and meet the selected nonzero parameter count. |
| Direct sparse, free architecture | No trained weights | Choose depth and width, with at most 86,420 dense parameters, and meet the selected nonzero parameter count. |
| Direct dense, fixed architecture | No trained weights | Use the selected architecture and its full 8,642-parameter budget. |
| Direct dense, free architecture | No trained weights | Choose depth and width, with at most 86,420 dense parameters. |

, pulled from [ODEBench](https://github.com/GPBench/ODEBench)

Some of the buzz about whether or not the model constructed the weights with or without evaluating intermediate constructions seems like it’s missing the point.  It doesn’t matter whether the model requires evaluating the constructed weights to achieve strong performance, and that’s for two reasons:

<ol>
<li>
All that should matter here is how much more quickly one can generate or edit neural networks than through gradient descent.
</li>
<li>
More importantly, how do you even define what it means to evaluate the constructed weights?
</li>
</ol>
{% endcomment %}
