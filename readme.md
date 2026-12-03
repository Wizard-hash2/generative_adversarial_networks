# Generative Adversarial Networks

This repository is a notebook-based introduction to generative modeling and GANs. It develops a fully connected GAN for handwritten-digit generation with MNIST, then explores a convolutional generator/discriminator and the ideas behind Wasserstein GANs (WGANs). Related material introduces autoencoders and variational autoencoders (VAEs), transposed convolution, batch normalization, and conditional image generation.

The implementation is exploratory Jupyter notebook code rather than a packaged Python library. The notebooks are the source of truth for the models and training workflow.

The original project points to Google Colab as a notebook environment: https://colab.research.google.com

## Repository map

| Notebook or directory | Role |
| --- | --- |
| [`GAN_file_1.ipynb`](./GAN_file_1.ipynb) | Defines and inspects small fully connected generator and discriminator networks. |
| [`define_trainiing_GAN.ipynb`](./define_trainiing_GAN.ipynb) | Sets up the dense MNIST GAN, dataset transforms, latent noise, and a forward-pass shape check. |
| [`gan_generator_pred.ipynb`](./gan_generator_pred.ipynb) | Trains the dense GAN, tracks discriminator/generator metrics, and visualizes generated samples across epochs. |
| [`convolutional_wasserstein_gan.ipynb`](./convolutional_wasserstein_gan.ipynb) | Extends the MNIST experiment with convolutional layers and discusses Wasserstein-GAN concepts. The implemented training objective is binary cross-entropy, not a WGAN objective (see [WGAN implementation note](#wgan-concepts-and-implementation-note)). |
| [`images/`](./images/) and the root-level PNG files | Diagrams and illustrations used by the README. |

## Workflow

The notebooks follow an educational progression:

1. **Build the adversarial model.** A generator maps random latent vectors to image-shaped outputs. A discriminator classifies real training images and generated images.
2. **Prepare MNIST.** `torchvision.datasets.MNIST` loads the training split. Images are converted to tensors and normalized with mean and standard deviation `0.5`, mapping pixel values to approximately `[-1, 1]`.
3. **Train in alternating steps.** The discriminator learns from real and detached generated samples; then the generator is updated to make generated samples score as real.
4. **Inspect learning.** The notebooks record losses and discriminator scores and use a fixed latent batch to visualize samples at selected epochs.
5. **Compare architectures and theory.** A convolutional model replaces dense image mappings with spatial convolutions, while accompanying diagrams and references introduce distribution distances and WGANs.

The training cells use shuffled batches of 32 and specify 100 epochs in the training notebooks. Device selection uses CUDA when available and otherwise CPU. Random seeds are set in notebook cells, but the notebooks do not define a repository-wide reproducibility or experiment-management layer.

## Model architecture

### Fully connected MNIST GAN

Each MNIST image is flattened from `1 × 28 × 28` into 784 features. The dense generator takes a 20-dimensional latent vector, applies a hidden linear layer with LeakyReLU, projects to 784 outputs, and applies `Tanh` to match the normalized image range. The discriminator maps the flattened image through a linear hidden layer, LeakyReLU, dropout (`p = 0.5`), and a one-unit sigmoid output.

### Convolutional MNIST GAN

The convolutional generator takes a 100-channel latent tensor with spatial shape `1 × 1`. A stack of `ConvTranspose2d` layers upsamples it to a single-channel `28 × 28` image; intermediate layers use batch normalization and LeakyReLU, and the output uses `Tanh`. The discriminator applies strided `Conv2d` layers to reduce the image spatially, with batch normalization in intermediate blocks, and ends with a sigmoid score.

These are educational prototypes: the notebooks contain the model definitions, data preparation, training loops, and plotting code directly rather than sharing a reusable implementation module.

## Adversarial objective and training algorithm

For the binary-classification GAN used in the training cells, let `x ~ p_data` be a real image, `z ~ p_z` a latent sample, and `G(z)` its generated image. The discriminator returns a probability `D(x)` that its input is real. With binary cross-entropy (BCE), the discriminator loss is

$$
L_D =
\mathbb{E}_{x \sim p_{\mathrm{data}}}[-\log D(x)]
+ \mathbb{E}_{z \sim p_z}[-\log(1 - D(G(z)))].
$$

The generator uses the non-saturating BCE objective implemented in the notebook:

$$
L_G =
\mathbb{E}_{z \sim p_z}[-\log D(G(z))].
$$

In practical terms, each minibatch performs these updates:

1. Evaluate the discriminator on real images with target label 1.
2. Generate images from noise, detach them from the generator graph, and evaluate them with target label 0.
3. Sum the real and fake discriminator losses, backpropagate, and update the discriminator.
4. Generate another noise batch, evaluate those samples with the discriminator using target label 1, and backpropagate through the discriminator into the generator.
5. Repeat over the data loader; retain losses, discriminator outputs, and fixed-noise sample grids for inspection.

The dense training cells use Adam with learning rate `0.0002` for both networks. In the convolutional section, the notebook specifies Adam learning rates `0.0003` for the generator and `0.0002` for the discriminator. The code uses PyTorch and TorchVision for model/data handling, NumPy for array utilities, and Matplotlib for plots.

## WGAN concepts and implementation note

The README diagrams and notebook references introduce the Earth Mover (Wasserstein-1) distance and the Kantorovich–Rubinstein dual formulation:

$$
W_1(p_{\mathrm{data}}, p_G)
= \sup_{\lVert f \rVert_{\mathrm{Lip}} \leq 1}
\left(
\mathbb{E}_{x \sim p_{\mathrm{data}}}[f(x)]
- \mathbb{E}_{z \sim p_z}[f(G(z))]
\right).
$$

Here, `f` is a 1-Lipschitz critic that scores samples; unlike a probability discriminator, its output is not constrained to `[0, 1]`. In the original clipped-weight WGAN, the critic is optimized to increase the real-minus-generated score difference, the generator is optimized to increase the generated score, and critic weights are clipped to enforce the Lipschitz constraint. The gradient-penalty variant uses a penalty on input-gradient norms instead of weight clipping.

**The notebook named `convolutional_wasserstein_gan.ipynb` does not implement either WGAN variant.** Its convolutional discriminator ends in `Sigmoid`, its training loss is `nn.BCELoss()`, and the training uses real/fake binary labels. There is no critic-score objective, weight clipping, or gradient-penalty term in the training code. Accordingly, the WGAN material here should be read as conceptual background and cited reading, not as a runnable WGAN implementation. The notebook’s convolutional training path is a BCE-based GAN.

## Diagrams and sample material

here are some of the taken images original image embed

![alt text](images/image.png)

![alt text](images/image-1.png)

![alt text](images/image-2.png)

![alt text](images/image-3.png)
![alt text](images/image-4.png)

![alt text](image.png)

![alt text](image-1.png)

![alt text](image-2.png)

![alt text](image-3.png)

## Background and further reading

These links are the papers, educational resources, and related projects referenced by the repository. They provide context and are not all implemented as notebook code.

### Generative models and autoencoders

- Goodfellow et al., [Generative Adversarial Nets](https://papers.nips.cc/paper/5423-generative-adversarial-nets.pdf) (2014).
- Vincent et al., *Learning useful representations in a deep network with a local denoising criterion* (2010): http://www.jmlr.org/papers/v11/vincent10a.html
- VAE overview: https://ideal.umd.edu/ML4ME_Textbook/part2/gen_models/VAEs.html
- Video introduction: https://www.youtube.com/watch?v=sVitINqA0dU
- Example of synthetic face generation: https://www.thispersondoesnotexist.com/

### Convolutional architecture and training

- Radford, Metz, and Chintala, *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks*: https://arxiv.org/pdf/1511.06434.pdf
- Dumoulin and Visin, *A Guide to Convolution Arithmetic for Deep Learning* (2018): https://arxiv.org/pdf/1603.07285.pdf
- Transposed-convolution overview: https://www.geeksforgeeks.org/machine-learning/what-is-transposed-convolutional-layer/
- Ioffe and Szegedy, *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*: https://arxiv.org/pdf/1502.03167.pdf
- *How Does Batch Normalization Help Optimization?*: http://papers.nips.cc/paper/7515-how-does-batch-normalization-help-optimization.pdf

### Wasserstein, conditional, and image-to-image GANs

- Arjovsky, Chintala, and Bottou, *Wasserstein GAN*: https://proceedings.mlr.press/v70/arjovsky17a/arjovsky17a.pdf
- Gulrajani et al., *Improved Training of Wasserstein GANs* (gradient penalty): https://arxiv.org/pdf/1704.00028
- Mirza and Osindero, *Conditional Generative Adversarial Nets*: https://arxiv.org/pdf/1411.1784.pdf
- Isola et al., *Image-to-Image Translation with Conditional Adversarial Networks*: https://arxiv.org/pdf/1611.07004.pdf
- A catalog of GAN models and applications: https://github.com/hindupuravinash/the-gan-zoo
