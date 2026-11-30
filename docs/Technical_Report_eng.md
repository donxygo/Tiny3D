# 1 Representation Design in Tiny3D

## 1.1 Representing Shapes with Sampled Point Clouds

Our first step is to convert a mesh into a discrete set of points as input to the encoder. Through positional encoding and attention, these sampled points are compressed into a set of latent vectors (a vecset) that represents the entire shape. Sampling quality therefore directly determines what the encoder can observe. The central sampling problem is to capture as much of the original mesh's geometry as possible with a limited number of points.

### 1.1.1 3DShape2VecSet

3DShape2VecSet uses a basic sampling strategy: uniformly sample a point set $P$ from the mesh surface, then use farthest point sampling (FPS) to obtain a smaller query point set $P_v$. During encoding, $P_v$ cross-attends to $P$ to produce representations of the query points, which collectively represent the whole shape.

The underlying assumption is that all regions of the mesh surface contribute equally to shape representation. However, flat regions and sharp edges differ substantially in information density. Under a limited sampling budget, uniform sampling severely undersamples high-frequency geometric features, limiting VAE reconstruction quality.

### 1.1.2 Dora

Dora argues that the sampling budget should prioritize high-frequency geometric features, such as sharp edges and detailed regions. Its sampling strategy has two paths:

- **Uniform sampling path**: uniformly sample a point set $P_u$ from the mesh surface.
- **Salient sampling path**: compute the dihedral angles between adjacent faces and mark edges above a predefined threshold as salient. Allocate an equal number of samples to each salient edge and sample uniformly along it to obtain the salient point set $P_s$.

The two point sets are independently downsampled using FPS and then combined into the final query point set $P_v$. During encoding, $P_v$ separately cross-attends to $P_u$ and $P_s$, combining uniform and salient information.

However, the strategy described in the Dora paper has a structural limitation. Consider a Baroque-style chair with extensive fine carving: the carved details contain many short edges with very large dihedral angles, while the overall structural contours, such as the junction between the backrest and seat, contain fewer, longer edges with moderately large dihedral angles. Allocating the same number of samples to every salient edge allows the carved details to consume most of the sampling budget, leaving only a few samples along the main contours. The resulting point cloud overemphasizes small details, potentially including modeling noise, while neglecting the overall structure and leaving the contours poorly represented.

The source of this bias is that the dihedral angle measures bending intensity but does not account for its spatial extent.

### 1.1.3 Edge Curvature Integral

A natural question is whether weighting samples by edge length would correct the bias introduced by equal allocation per edge. This appears reasonable: allocating samples in proportion to salient edge length is effectively length-weighted uniform sampling over the salient edge set. However, it introduces another problem: one extremely long but only mildly salient edge may overwhelm a hundred short, highly salient edges, emphasizing long, gently bending contours while neglecting small, sharp details. Thus, neither bending intensity nor edge length alone is a sufficient measure.

What we want to measure is each edge's contribution to the shape, accounting for both **bending intensity** and **the spatial extent of that bending**. In geometric processing, an edge's contribution to the overall structure should scale with "bending magnitude × spatial extent." This is essentially the dihedral angle integrated along the edge, or the **total bending contribution** of that edge. We call this the **Edge Curvature Integral**.

For a mesh edge $e_i$, its curvature integral $C_i$ is defined as:

$$ C_i = \theta_i \cdot L_i $$

where:

- $\theta_i$ is the edge's dihedral angle in radians, measuring bending intensity;
- $L_i$ is its geometric length, measuring the spatial extent of the bending.

The product $\theta_i \cdot L_i$ measures the edge's total bending contribution over its spatial extent, rather than its peak bending intensity or length alone. For the Baroque chair example:

| Edge type | Dihedral angle $\theta$ | Edge length $L$ | Curvature integral $C$ | Number of edges | Total weight |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Main structural contour edges | $35^\circ$ (0.61 rad) | 10.0 cm | **6.1** | 10 | 61.0 |
| Fine carved-detail edges | $60^\circ$ (1.05 rad) | 0.1 cm | **0.105** | 100 | 10.5 |

We retain Dora's dihedral-angle threshold: an edge is salient if its angle exceeds the threshold. We then use $C = \theta \cdot L$ as its sampling weight. Each long contour edge has a much larger curvature integral than a carved-detail edge (6.1 versus 0.105), giving it a sampling density consistent with its structural contribution. Although each carved-detail edge has a lower weight, their large number gives them a total weight of 10.5, within the same order of magnitude as the contour edges' 61.0, so they are not collectively crowded out by long edges. The allocation balances the two groups according to their total bending contributions: long edges do not dominate solely because of their length, and numerous fine details do not dominate solely because of their count. In practice, visual inspection shows good coverage of both prominent contours and fine details.

## 1.2 Representation Design for the Prediction Heads

Given a vecset sampled from the latent space or obtained by encoding a shape, the decoder produces a geometric representation at any query location. Representation design therefore determines what the decoder should output at each location: an SDF value, an occupancy probability, or richer geometric quantities. These pointwise predictions are organized into a structured representation and converted into a mesh using the corresponding surface extraction algorithm.

### 1.2.1 Fundamental Limitations of SDF + Marching Cubes

The combination of a signed distance function (SDF) and Marching Cubes has been a standard pipeline for 3D surface reconstruction for decades. An SDF represents a shape as a scalar function $\phi(\mathbf{x})$: for any spatial point $\mathbf{x}$, it returns the distance to the nearest surface, with positive values outside, negative values inside, and zero on the surface. Its zero level set, $\phi(\mathbf{x}) = 0$, defines the target surface. Marching Cubes converts this continuous field into a discrete triangle mesh: it traverses the voxels, uses the signs of the SDF at each voxel's eight corners to determine surface intersections, locates intersections along edges through linear interpolation, and generates local triangles using a predefined lookup table.

This pipeline has reconstruction drawbacks, such as a tendency to smooth sharp edges and lose information. Its more fundamental limitation is the requirement for watertightness: defining an SDF requires a clear distinction between inside and outside, which calls for a watertight model. Many geometric structures, such as thin sheets and surfaces with open boundaries, do not naturally satisfy this requirement. These are not necessarily accidental cracks introduced during modeling; they can reflect fundamentally different topology. Forcing such structures to become watertight changes the geometry and may destroy the original topology. Several categories in ModelNet40, the dataset used by Tiny3D, contain many thin-sheet structures, including bookshelves.

### 1.2.2 FCT: Faithful Contour Tokens

While looking for an alternative to SDF + Marching Cubes, I came across Faithful Contouring, a work released by the Meshy research team in early 2026. Its motivation is captured by the phrase "Enough with SDF + Marching Cubes? Time to bring geometry back": start from geometry itself rather than extracting a surface indirectly from a distance field.

FCT's central innovation is to eliminate SDF/UDF conversion and isosurface extraction, operating directly on the original triangle mesh. It identifies all voxels intersecting the surface and solves for a compact set of local features in each voxel, called Faithful Contour Tokens (FCTs). Each token has 18 dimensions:

- A 3D **anchor**: a representative surface anchor position obtained by solving a QEF.
- A 3D **normal**: the surface normal direction.
- Twelve **edge flux signs**: values in $\{-1, 0, +1\}$ indicating whether the surface crosses each of the voxel's 12 edges and the crossing direction.

During decoding, `FCTDecoder` visits every edge with nonzero flux, i.e., an edge crossed by the surface. It finds the four incident voxels, connects their anchors into a quadrilateral, and triangulates it using the normals, directly reconstructing the mesh.

Instead of describing the shape through a global distance field, FCT directly encodes local intersections between the surface and voxel boundaries. It therefore requires neither watertight preprocessing nor a prescribed topology, and can reconstruct sharp edges, open surfaces, and non-manifold geometry with near-lossless fidelity to the original surface.

### 1.2.3 FCF: Faithful Contour Field

Choosing FCT exposes a fundamental mismatch: FCT is discrete, with its four features defined on discrete voxels, whereas the attention-based decoder needs to answer queries at arbitrary continuous coordinates $(x, y, z)$. The decoder queries continuous space, but FCT is defined only on a discrete grid.

The key observation is that FCT describes local surface intersections and need not be tied to a predetermined voxel grid. At any continuous point, we can construct a voxel-sized cube centered on that point and solve for its FCT features. This extends FCT to the continuous domain and can provide denser supervision, allowing the network to learn smooth interpolation of continuous features.

We therefore conceptually extend FCT's four features so that they are defined throughout continuous space. Extending active, anchor, and normal is relatively natural: their definitions are generalized from discrete voxel positions to arbitrary continuous locations.

> Let $M \subset \mathbb{R}^3$ be a mesh surface, and let $\mathbb{R}^+$ denote the positive real numbers. For any $r > 0$ and $p \in \mathbb{R}^3$, let $V(r, p)$ be the axis-aligned cube centered at $p$ with side length $r$.
>
> **Definition 1 (Active Field)**
>
> The active field $A: \mathbb{R}^+ \times \mathbb{R}^3 \to \{0, 1\}$ is defined as:
>
> $$
> A(r, p) =
> \begin{cases}
> 1, & V(r, p) \cap M \neq \emptyset \\
> 0, & V(r, p) \cap M = \emptyset
> \end{cases}
> $$
>
> Thus, $A(r, p)$ indicates whether the cube centered at $p$ with side length $r$ intersects the mesh surface.
>
> **Definition 2 (Anchor Field)**
>
> The anchor field $\mathcal{A}: \mathbb{R}^+ \times \mathbb{R}^3 \to \mathbb{R}^3$ is defined as:
>
> $$
> \mathcal{A}(r, p) =
> \begin{cases}
> a(r, p), & A(r, p) = 1 \\
> \mathbf{0}, & A(r, p) = 0
> \end{cases}
> $$
>
> Here, $a(r, p) \in M$ is a representative point of the surface within $V(r, p)$, obtained by minimizing a quadratic error function (QEF), the sum of squared point-to-tangent-plane distances over $V(r, p) \cap M$.
>
> **Definition 3 (Normal Field)**
>
> The normal field $\mathcal{N}: \mathbb{R}^+ \times \mathbb{R}^3 \to \mathbb{R}^3$ is defined as:
>
> $$
> \mathcal{N}(r, p) =
> \begin{cases}
> n(r, p), & A(r, p) = 1 \\
> \mathbf{0}, & A(r, p) = 0
> \end{cases}
> $$
>
> Here, $n(r, p) \in S^2$ is the weighted average surface normal within $V(r, p)$, with weights given by the areas of the triangles clipped to the cube.

Extending flux requires a change in perspective.

The original FCT uses 12-dimensional flux around a voxel to describe surface crossings. This introduces a difficult global consistency constraint: neighboring voxels sharing an edge must predict the same flux for that edge at different query locations.

Assuming the network can learn the structure of these continuous fields from sampled supervision and predict values at unsupervised positions, we replace the 12-dimensional surrounding-edge flux with 3D center flux supervised at active voxel centers. We take three voxel-length segments centered at the voxel center, one along each of the X, Y, and Z axes, and compute their surface-crossing directions. At inference time, querying the center flux at each voxel edge midpoint and selecting its corresponding axial component recovers the 12-dimensional edge flux required by `FCTDecoder`. Our hypothesis is that supervising the 3D center flux only at active voxel centers can enable the network to predict the flux on the voxels' 12 edges. This keeps training and data processing simple while encouraging regularity in the feature field.

> **Definition 4 (Flux Field)**
>
> Let $M \subset \mathbb{R}^3$ be a mesh surface, and let $\{e_x, e_y, e_z\}$ be the standard coordinate-axis unit vectors. For any $r > 0$ and $p \in \mathbb{R}^3$, let $S_e(r, p)$ be the segment centered at $p$, aligned with axis $e$, and of length $r$:
>
> $$
> S_e(r, p) = \left\{ p + t \, e \;\middle|\; t \in \left[-\tfrac{r}{2}, \tfrac{r}{2}\right] \right\}
> $$
>
> The flux field $\mathcal{F}: \mathbb{R}^+ \times \mathbb{R}^3 \to \{-1, 0, +1\}^3$ is defined as:
>
> $$
> \mathcal{F}(r, p) = \bigl(f_x(r, p),\; f_y(r, p),\; f_z(r, p)\bigr)
> $$
>
> Each component $f_e(r, p) \in \{-1, 0, +1\}$ is defined as:
>
> $$
> f_e(r, p) =
> \begin{cases}
> 0, & S_e(r, p) \cap M = \emptyset \\[4pt]
> \mathrm{sign}\bigl(e \cdot n(q)\bigr), & \text{otherwise, choose } q \in S_e(r, p) \cap M \text{ minimizing } |e \cdot n(q)|
> \end{cases}
> $$
>
> Here, $n(q)$ is the unit surface normal at the intersection point $q$, and $\mathrm{sign}(\cdot)$ takes values in $\{-1, +1\}$.
>
> In other words, $f_e(r, p)$ indicates whether the voxel-length segment centered at $p$ along axis $e$ is crossed by the surface, and whether the crossing direction aligns with ($+1$) or opposes ($-1$) that axis. The three segments provide the three components of the center-flux field.

This completes the construction of FCF: FCT is extended from discrete voxel tokens to fields defined over continuous space. The model effectively learns the properties of a voxel-sized cube sliding continuously through space: at any location, it predicts the active, anchor, normal, and flux fields of the cube centered there.

This query formulation resembles the learning paradigm validated by 3DShape2VecSet. In particular, the active field and the three directional flux fields have mathematical behavior similar to occupancy and SDF fields. The difference is that FCF supplies richer, more structured supervision, with four tasks sharing the same query location and providing mutual regularization.

In this sense, FCF transfers an established neural-field learning paradigm to a representation that is more faithful to geometry, rather than introducing an entirely untested learning task. This provides some support for its learnability, scalability, and trainability.

<br>
<br>

# 2 Tiny3D VAE Architecture

Tiny3D's VAE uses a vector-set (vecset) latent representation. Its overall architecture follows 3DShape2VecSet and is adapted for Faithful Contour Field (FCF) supervision. The goal is to encode an input point cloud into compact latent variables, decode a structured geometric feature field at arbitrary continuous query locations, and use prediction heads to produce FCF's four components: active, anchor, normal, and flux fields.

## 2.1 Architecture Overview

The VAE consists of three parts:

- **Encoder**: maps the sampled point cloud to latent distribution parameters $\mu$ and $\log \sigma^2$.
- **Decoder**: maps sampled latent variables to a vector set and produces feature vectors at arbitrary query locations.
- **Prediction heads (`S1_Model`)**: predict the four FCF geometric fields from the decoder features.

The data flow is as follows:

1. The input consists of uniformly sampled points $P_u$, salient points $P_s$, and query points $P_v$ obtained by FPS downsampling.
2. The encoder uses $P_v$ as queries to cross-attend separately to $P_u$ and $P_s$, fuses the results, and applies self-attention to obtain a vector set.
3. Linear layers predict $\mu$ and $\log \sigma^2$ from the vector set, and reparameterization produces latent variables $z$.
4. The decoder maps $z$ back to a vector set and outputs a feature vector $\mathbf{f}(\mathbf{x})$ at any query coordinate $\mathbf{x}$.
5. The prediction heads map $\mathbf{f}(\mathbf{x})$ to activity, anchor, normal, and 3D center flux.

The main model configuration is:

| Parameter | Value | Description |
|:---|:---|:---|
| `NUM_VEC` | 512 | Number of vectors in the vector set |
| `DIM_VEC` | 384 | Vector feature dimension |
| `DIM_LATENT` | 32 | Latent dimension per vector |
| `RESOLUTION` | 512 | Voxel resolution |
| `DIM_FEATURE_FIELD` | 64 | Decoder output feature dimension |
| `POS_EMB_FREQS` | 6 | Number of Fourier positional encoding frequencies |
| `POS_EMB_LAYERS` | 3 | Number of positional encoding MLP layers |

## 2.2 Encoder

The encoder consists of `Shape2Vecset` and `Encoder`.

### 2.2.1 Shape2Vecset

`Shape2Vecset` converts the point cloud into a vector set. Its inputs are query points $P_q \in \mathbb{R}^{B \times N_q \times 3}$ (i.e., $P_v$), uniform points $P_u \in \mathbb{R}^{B \times N_u \times 3}$, and salient points $P_s \in \mathbb{R}^{B \times N_s \times 3}$. All points first pass through a shared positional encoding module, `PosEmb`, to obtain `DIM_VEC`-dimensional features.

Encoding proceeds along two parallel paths:

- **Uniform path**: $P_q$ queries $P_u$ through `ENC_CA_BLOCKS` instances of `CrossAttentionTransformerBlock`, producing features $C_u$.
- **Salient path**: $P_q$ queries $P_s$ through the same number of cross-attention blocks, producing features $C_s$.

The two outputs are added:

$$
\text{vecset}_0 = C_u + C_s
$$

The result passes through `ENC_SA_BLOCKS` instances of `SelfAttentionTransformerBlock` to obtain the final vector set:

$$
\text{vecset} = \text{SA}(\text{vecset}_0) \in \mathbb{R}^{B \times N_q \times D_{\text{vec}}}
$$

where $D_{\text{vec}} = 384$.

### 2.2.2 Encoder

`Encoder` adds layer normalization and linear projections on top of `Shape2Vecset` to predict the latent distribution parameters:

$$
\mu = W_\mu \cdot \text{LN}(\text{vecset}), \qquad \log \sigma^2 = W_{\log\sigma^2} \cdot \text{LN}(\text{vecset})
$$

Here, $\mu, \log \sigma^2 \in \mathbb{R}^{B \times N_q \times D_{\text{latent}}}$, with $D_{\text{latent}} = 32$.

## 2.3 Decoder

`Decoder` produces feature vectors at arbitrary query locations from the latent variables. Its inputs are $z \in \mathbb{R}^{B \times N_q \times D_{\text{latent}}}$ and query coordinates $\mathbf{x} \in \mathbb{R}^{B \times N_{\text{query}} \times 3}$.

Decoding proceeds as follows:

1. **Latent projection**: a linear layer maps $z$ to a vector set:
   $$
   \text{vecset} = W_{\text{latent2vec}} \cdot z \in \mathbb{R}^{B \times N_q \times D_{\text{vec}}}
   $$
2. **Self-attention refinement**: `DEC_SA_BLOCKS` self-attention blocks refine the vector set:
   $$
   \text{vecset} \leftarrow \text{SA}(\text{vecset})
   $$
3. **Query positional encoding**: Fourier positional encoding and projection are applied to $\mathbf{x}$:
   $$
   \mathbf{q} = \text{PosEmb}(\mathbf{x}) \in \mathbb{R}^{B \times N_{\text{query}} \times D_{\text{vec}}}
   $$
4. **Cross-attention**: $\mathbf{q}$ queries the refined vector set through `DEC_CA_BLOCKS` cross-attention blocks:
   $$
   \mathbf{q} \leftarrow \text{CA}(\mathbf{q}, \text{vecset})
   $$
5. **Feature field output**: an MLP maps query features to `DIM_FEATURE_FIELD` dimensions:
   $$
   \mathbf{f}(\mathbf{x}) = \text{MLP}(\mathbf{q}) \in \mathbb{R}^{B \times N_{\text{query}} \times 64}
   $$

The decoder also provides two inference-only methods:

- `latents2vecset`: performs only the latent-to-vector projection and self-attention, without spatial queries.
- `query_feature_field`: directly produces the feature field from a given vector set and query coordinates, enabling efficient inference.

## 2.4 Prediction Heads and FCF Supervision

`S1_Model` wraps the VAE and four linear prediction heads, mapping the decoder feature vector $\mathbf{f}(\mathbf{x})$ to FCF's four components:

| Prediction head | Output dimensions | Meaning | Supervision |
|:---|:---|:---|:---|
| `active_head` | 1 | Activity logits | Whether the voxel intersects the surface (0/1) |
| `anchor_head` | 3 | Anchor position | QEF-derived representative surface point |
| `normal_head` | 3 | Surface normal | Area-weighted average normal |
| `flux_head` | 9 | 3D center-flux logits | Crossing direction $\{-1,0,+1\}$ for each of the three axes |

The forward pass returns `mu`, `logvar`, and a dictionary `fc_field` containing:

```python
fc_field = {
    'active_logits': self.active_head(feature_field),   # (B, N, 1)
    'anchor': self.anchor_head(feature_field),          # (B, N, 3)
    'normal': self.normal_head(feature_field),          # (B, N, 3)
    'flux_3_logits': self.flux_head(feature_field)      # (B, N, 9)
}
```

### 2.4.1 Loss Functions

`S1_loss` combines four geometric supervision terms with KL divergence. Let the active mask be $m = \text{active\_gt}$ and the active-point count be $N_{\text{active}} = \sum m + \epsilon$. The individual losses are:

- **Activity loss**:
  $$
  \mathcal{L}_{\text{active}} = \text{BCE}(\text{active\_logits}, \text{active\_gt})
  $$
- **Anchor loss** (evaluated only at active points):
  $$
  \mathcal{L}_{\text{anchor}} = \frac{1}{N_{\text{active}}} \sum m \cdot \|\hat{\mathbf{a}} - \mathbf{a}\|_2^2
  $$
- **Normal loss** (cosine similarity):
  $$
  \mathcal{L}_{\text{normal}} = \frac{1}{N_{\text{active}}} \sum m \cdot \left(1 - \cos(\hat{\mathbf{n}}, \mathbf{n})\right)
  $$
- **Flux loss** (cross-entropy, evaluated per axis):
  $$
  \mathcal{L}_{\text{flux}} = \frac{1}{N_{\text{active}}} \sum m \cdot \text{CE}(\hat{\mathbf{f}}, \mathbf{f})
  $$
  The flux labels $\{-1,0,+1\}$ are mapped to class indices $\{0,1,2\}$, respectively.

The total FCF loss is a weighted sum:

$$
\mathcal{L}_{\text{FCF}} = \lambda_{\text{active}} \mathcal{L}_{\text{active}} + \lambda_{\text{anchor}} \mathcal{L}_{\text{anchor}} + \lambda_{\text{normal}} \mathcal{L}_{\text{normal}} + \lambda_{\text{flux}} \mathcal{L}_{\text{flux}}
$$

Each weight is the product of a balancing coefficient and a priority coefficient:

```python
LAMBDA_ACTIVE = BALANCE_ACTIVE * PRIORITY_ACTIVE   # 2.85 * 1.0
LAMBDA_ANCHOR = BALANCE_ANCHOR * PRIORITY_ANCHOR   # 1.00 * 1.0
LAMBDA_NORMAL = BALANCE_NORMAL * PRIORITY_NORMAL   # 1.61 * 1.0
LAMBDA_FLUX   = BALANCE_FLUX   * PRIORITY_FLUX     # 0.82 * 1.0
```

KL divergence uses an annealing schedule:

$$
\mathcal{L}_{\text{KL}} = \alpha(e) \cdot \beta_{\text{KL}} \cdot D_{\text{KL}}(q(z|\mathbf{x}) \| \mathcal{N}(0,I))
$$

where $\alpha(e) = \frac{1 - \cos(\pi \cdot \min(1, (e-1)/E_{\text{anneal}}))}{2}$, $E_{\text{anneal}} = 40$, and $\beta_{\text{KL}} = 0.1$.

The total loss is:

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{FCF}} + \mathcal{L}_{\text{KL}}
$$

### 2.4.2 FCT Extraction at Inference Time

`S1_Model.extract_fct` extracts FCT results from the trained model:

1. Encode the input point cloud to obtain $\mu$, and use $\mu$ directly as the latent variables without sampling.
2. Obtain the vector set using `latents2vecset`.
3. Traverse all voxels in chunks, query the feature field, and predict activity. Retain voxels whose probabilities exceed the threshold.
4. For active voxels, predict anchors and normals, and call `build_flux_12` to construct the 12-dimensional edge flux.

The core logic of `build_flux_12` is:

- Retrieve the 12 edge indices of each active voxel and deduplicate them to obtain unique edges.
- Compute each edge's midpoint coordinates and axis direction.
- Query the center-flux field at each midpoint and select the corresponding axial component to obtain the edge's flux sign.
- Use the inverse mapping to reconstruct the 12-dimensional edge flux for each voxel.

This converts the continuous center-flux field into the discrete edge flux required by FCT, bridging FCF and FCT.

## 2.5 Training Strategy

Training settings are defined in `TrainConfig`. The main strategies are:

- **Optimizer**: AdamW, learning rate $5 \times 10^{-5}$, weight decay $10^{-5}$.
- **Learning-rate schedule**: linear warmup for 10 iterations, followed by cosine annealing to a minimum learning rate of $10^{-6}$.
- **Gradient clipping**: maximum norm of 1.0.
- **KL annealing**: gradually increase the KL weight over the first 40 epochs.
- **Hard-negative sampling**: increase the number of hard negatives with the epoch, reaching $32 \times 32 = 1024$ between epochs 1 and 32, with a shell radius of 30. The remaining negatives are sampled uniformly.
- **Sampling budget**: 4096 active voxels and 2048 negative samples (hard and uniform) per shape.
- **Batch size**: 4 for training and 8 for validation.
- **Training duration**: 100 epochs, with validation every 5 epochs and checkpoint saving every 10 epochs.

Each shape in the dataset provides `pu.npy`, `ps.npy`, `pv.npy`, `fct.npz`, and `flux_3.npz`. `fct.npz` contains active voxel indices, anchors, normals, and edge flux; `flux_3.npz` contains 3D center-flux labels. During training, a fixed number of active voxels is sampled randomly, along with hard negatives and uniform negatives, to form the query point set and its corresponding FCF supervision.

## 2.6 VAE Architecture Diagram

```
                           ┌──────────────────────────────────────────────┐
                           │                 ENCODER                      │
                           │                                              │
   Pu (N_u × 3) ─PosEmb─┐  │                                              │
                        ├─►│─ CA(Pv, Pu) ─► Cu ─┐                         │
   Pv (N_q × 3) ─PosEmb─┤  │                    ├─► ⊕ ─► SA (×6)         │
                        ├─►│─ CA(Pv, Ps) ─► Cs ─┘       (512 × 384)       │
   Ps (N_s × 3) ─PosEmb─┘  │                                |             │
                           │                                ▼             │
                           │                              vecset          │
                           │                            (512 × 384)       │
                           │                                │             │
                           │                                ▼             │
                           │                        LN ─► (μ, logσ²)      │
                           │                            (512 × 32)        │
                           │                                │             │
                           │                          reparam ─► z        │
                           └────────────────────────────────┼─────────────┘
                                                            │
                           ┌────────────────────────────────┼─────────────┐
                           │                 DECODER        ▼             │
                           │                                              │
                           │   z ─► Linear ─► vecset ─► SA(×3) ─► vecset' │
                           │                                       │      │
                           │   x (query) ─► PosEmb ─► q ─► CA(q, vecset') │
                           │                                       │      │
                           │                                       ▼      │
                           │                       feature field (N × 64) │
                           └────────────────────────────────┼─────────────┘
                                                            │
                           ┌────────────────────────────────┼─────────────┐
                           │              HEADS             ▼             │
                           │                                              │
                           │   ┌────────┬────────┬────────┬────────────┐  │
                           │   │active 1│anchor 3│normal 3│ flux_3  9  │  │
                           │   └────────┴────────┴────────┴────────────┘  │
                           │            FCF @ query point                 │
                           └──────────────────────────────────────────────┘

   Training supervision:  active (BCE)  +  anchor (MSE)  +  normal (cos)  +  flux (CE)  +  KL (annealed)
   Inference pipeline:  active > τ ─► (anchor, normal) + build_flux_12 ─► FCTDecoder ─► Mesh
```

Legend:

- `⊕`: elementwise addition; `CA`: cross-attention; `SA`: self-attention; `×k`: repeat a block k times.
- Input sets `Pu / Ps / Pv` come from uniform sampling, salient sampling, and FPS downsampling, respectively.
- The four output heads share the same query locations and provide mutual regularization.

## 2.7 Summary

Tiny3D's VAE builds on the vector-set representation of 3DShape2VecSet. Dual-path cross-attention combines uniform and salient geometric information, while the decoder produces FCF's four components as continuous neural fields. The prediction heads and loss functions jointly supervise activity, surface position, normals, and flux direction, providing structured geometric information for subsequent FCT reconstruction. KL annealing, hard-negative sampling, and weighted component losses support latent-space regularization and geometric-field prediction accuracy.

<br>
<br>
