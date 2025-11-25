"""
Based on the code by Jason Brownlee from his blogs on https://machinelearningmastery.com/
I seriously urge everyone to follow his blogs and get enlightened. 
I am adapting his code to various applications but original credit goes to Jason. 

Conditional GAN that generates images using a random latent vector and corresponding label as input.
Conditional GANs can be used to supply a label during training so the latent vector 
can be associated with a specific label - making the generation of images predictable. 

Following code trains and generates images based on the CIFAR-10 dataset.
"""

from numpy import zeros, ones, asarray
from numpy.random import randn, randint
from keras.datasets.cifar10 import load_data
from keras.optimizers import Adam
from keras.models import Model, load_model
from keras.layers import Input, Dense, Reshape, Flatten, Conv2D, Conv2DTranspose
from keras.layers import LeakyReLU, Dropout, Embedding, Concatenate
from matplotlib import pyplot as plt
import numpy as np

# Load data and plot to get a quick understanding
# CIFAR-10 classes are: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

(trainX, trainy), (testX, testy) = load_data()

# Plot 25 images
for i in range(25):
    plt.subplot(5, 5, 1 + i)
    plt.axis('off')
    plt.imshow(trainX[i])
plt.show()

# Define generator, discriminator, gan, and other helper functions
# We will use the functional way of defining the model as we have multiple inputs; 
# both images and corresponding labels.

# Define the standalone discriminator model
def define_discriminator(in_shape=(32, 32, 3), n_classes=10):
    # Label input
    in_label = Input(shape=(1,))
    # Embedding for categorical input
    li = Embedding(n_classes, 50)(in_label)
    # Scale up to image dimensions with linear activation
    n_nodes = in_shape[0] * in_shape[1]
    li = Dense(n_nodes)(li)
    # Reshape to additional channel
    li = Reshape((in_shape[0], in_shape[1], 1))(li)
    
    # Image input
    in_image = Input(shape=in_shape)
    # Concat label as a channel
    merge = Concatenate()([in_image, li])
    
    # Downsample
    fe = Conv2D(128, (3, 3), strides=(2, 2), padding='same')(merge)
    fe = LeakyReLU(negative_slope=0.2)(fe)
    fe = Conv2D(128, (3, 3), strides=(2, 2), padding='same')(fe)
    fe = LeakyReLU(negative_slope=0.2)(fe)
    fe = Flatten()(fe)
    fe = Dropout(0.4)(fe)
    out_layer = Dense(1, activation='sigmoid')(fe)
    
    # Define model
    model = Model([in_image, in_label], out_layer)
    # Compile model
    opt = Adam(learning_rate=0.0002, beta_1=0.5)
    model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])
    return model

# Define the standalone generator model
def define_generator(latent_dim, n_classes=10):
    # Label input
    in_label = Input(shape=(1,))
    # Embedding for categorical input
    li = Embedding(n_classes, 50)(in_label)
    # Linear multiplication
    n_nodes = 8 * 8
    li = Dense(n_nodes)(li)
    # Reshape to additional channel
    li = Reshape((8, 8, 1))(li)
    
    # Image generator input
    in_lat = Input(shape=(latent_dim,))
    # Foundation for 8x8 image
    n_nodes = 128 * 8 * 8
    gen = Dense(n_nodes)(in_lat)
    gen = LeakyReLU(negative_slope=0.2)(gen)
    gen = Reshape((8, 8, 128))(gen)
    
    # Merge image gen and label input
    merge = Concatenate()([gen, li])
    # Upsample to 16x16
    gen = Conv2DTranspose(128, (4, 4), strides=(2, 2), padding='same')(merge)
    gen = LeakyReLU(negative_slope=0.2)(gen)
    # Upsample to 32x32
    gen = Conv2DTranspose(128, (4, 4), strides=(2, 2), padding='same')(gen)
    gen = LeakyReLU(negative_slope=0.2)(gen)
    # Output
    out_layer = Conv2D(3, (8, 8), activation='tanh', padding='same')(gen)
    
    # Define model
    model = Model([in_lat, in_label], out_layer)
    return model

# Define the combined generator and discriminator model, for updating the generator
def define_gan(g_model, d_model):
    # Make the discriminator not trainable
    d_model.trainable = False
    # Get noise and label inputs from the generator model
    gen_noise, gen_label = g_model.input
    # Get image output from the generator model
    gen_output = g_model.output
    # Generator image output and corresponding input label are inputs to the discriminator
    gan_output = d_model([gen_output, gen_label])
    # Define gan model as taking noise and label and outputting a classification
    model = Model([gen_noise, gen_label], gan_output)
    # Compile model
    opt = Adam(learning_rate=0.0002, beta_1=0.5)
    model.compile(loss='binary_crossentropy', optimizer=opt)
    return model

# Load CIFAR-10 images
def load_real_samples():
    (trainX, trainy), (_, _) = load_data()
    X = trainX.astype('float32')
    X = (X - 127.5) / 127.5
    return [X, trainy]

# Select real samples
def generate_real_samples(dataset, n_samples):
    images, labels = dataset
    ix = randint(0, images.shape[0], n_samples)
    X, labels = images[ix], labels[ix]
    y = ones((n_samples, 1))
    return [X, labels], y

# Generate points in latent space as input for the generator
def generate_latent_points(latent_dim, n_samples, n_classes=10):
    x_input = randn(latent_dim * n_samples)
    z_input = x_input.reshape(n_samples, latent_dim)
    labels = randint(0, n_classes, n_samples)
    return [z_input, labels]

# Use the generator to generate n fake examples, with class labels
def generate_fake_samples(generator, latent_dim, n_samples):
    z_input, labels_input = generate_latent_points(latent_dim, n_samples)
    images = generator.predict([z_input, labels_input])
    y = zeros((n_samples, 1))
    return [images, labels_input], y

# Train the generator and discriminator
def train(g_model, d_model, gan_model, dataset, latent_dim, n_epochs=1, n_batch=128):
    bat_per_epo = int(dataset[0].shape[0] / n_batch)
    half_batch = int(n_batch / 2)
    
    # Manually enumerate epochs
    for i in range(n_epochs):
        # Enumerate batches over the training set
        for j in range(20):
            # Train the discriminator on real and fake images, separately (half batch each)
            # Get randomly selected 'real' samples
            [X_real, labels_real], y_real = generate_real_samples(dataset, half_batch)
            d_loss_real, _ = d_model.train_on_batch([X_real, labels_real], y_real)
            
            # Generate 'fake' examples
            [X_fake, labels_fake], y_fake = generate_fake_samples(g_model, latent_dim, half_batch)
            d_loss_fake, _ = d_model.train_on_batch([X_fake, labels_fake], y_fake)
            
            # Prepare points in latent space as input for the generator
            [z_input, labels_input] = generate_latent_points(latent_dim, n_batch)
            y_gan = ones((n_batch, 1))
            g_loss = gan_model.train_on_batch([z_input, labels_input], y_gan)
            
            # Print losses on this batch
            print('Epoch>%d, Batch%d/%d, d1=%.3f, d2=%.3f g=%.3f' %
                (i+1, j+1, bat_per_epo, d_loss_real, d_loss_fake, g_loss))

# Train the GAN

# Size of the latent space
latent_dim = 100
# Create the discriminator
d_model = define_discriminator()
# Create the generator
g_model = define_generator(latent_dim)
# Create the GAN
gan_model = define_gan(g_model, d_model)
# Load CIFAR-10 data
dataset = load_real_samples()
# Train model
train(g_model, d_model, gan_model, dataset, latent_dim)

# Generate images using the trained generator model
def generate_and_plot_images(generator, latent_dim, n_samples=100):
    # Prepare points in latent space as input for the generator
    z_input, labels_input = generate_latent_points(latent_dim, n_samples)
    # Predict images
    X = generator.predict([z_input, labels_input])
    # Scale from [-1, 1] to [0, 1]
    # X = (X + 1) / 2.0
    X = ((X*127.5)+127.5).astype(np.uint8)
    # Plot images
    for i in range(n_samples):
        plt.subplot(10, 10, 1 + i)
        plt.axis('off')
        plt.imshow(X[i])
    plt.show()

# Generate and plot images
generate_and_plot_images(g_model, latent_dim)
