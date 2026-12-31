# a file for the independent model class
"""
Mathematical Background:
------------------------
Given an ensemble of N binary variables, where each variable at any sample
is represented as x_i in {0, 1}:
A full population state is described by a binary word x = (x_1, x_2, ..., x_N) in {0, 1}^N.
There are 2^N possible states, which requires (2^N - 1) free parameters to fully characterize.

The Maximum Entropy principle seeks a probability distribution P(x) that maximizes
Shannon entropy:
    S = - sum_{x} P(x) * log P(x)

Subject to empirical constraints derived from observed data:
    1. Normalization constraint:
       sum_{x} P(x) = 1

    2. First-order constraints (individual means / marginals):
       <x_i>_model = <x_i>_data  for all i in {1, ..., N}

    3. Second-order constraints (pairwise correlations / co-occurrences):
       <x_i * x_j>_model = <x_i * x_j>_data  for all pairs i < j

Constrained Optimization (Lagrangian):
--------------------------------------
Solving for P(x) yields the Boltzmann (Ising-like) distribution:
    P(x) = (1 / Z) * exp( sum_i h_i * x_i + sum_{i < j} J_ij * x_i * x_j )

Where the partition function Z(h, J) normalizes the distribution:
    Z(h, J) = sum_{x in {0,1}^N} exp( sum_i h_i * x_i + sum_{i < j} J_ij * x_i * x_j )

Evaluation via Multi-Information Explained (Schneidman et al., Nature 2006):
----------------------------------------------------------------------------
    I_N = S_1 - S_N   (Total empirical correlation structure)
    I_2 = S_1 - S_2   (Structure explained by 2nd-order terms - using our model)
    Fraction Explained = I_2 / I_N * 100%
"""
import itertools
import numpy as np
from matplotlib import pyplot as plt
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class PairwiseMEModel(nn.Module):
    """
    A PyTorch implementation of a pairwise maximum entropy model for binary neurons.
    The loss function is the negative log-likelihood of the data samples,
      given the model parameters (factors).
    """
    def __init__(self, n_neurons: int, non_zero_init=False, given_factors=None):
        """
        Initializes the PairwiseMEModel with the specified number of neurons.
        the model parameters (factors) are initialized to zero and will be learned during training.
        There are n_neurons parameters for the means and n_neurons*(n_neurons-1)/2 parameters for the pairwise correlations.
        They're stored in a single 1D tensor of size n_neurons + n_neurons*(n_neurons-1)/2, 
        by the following order: first the means, then the correlations in the order of upper triangle of the correlation matrix (excluding diagonal)
        which goes the same flattening order as torch.triu_indices(n_neurons, n_neurons, offset=1) does.
        """
        super(PairwiseMEModel, self).__init__()
        self.size = n_neurons
        # Check if CUDA (GPU) is available and use it as the device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Initialize alpha parameters for each neuron
        num_factors = n_neurons + (n_neurons * (n_neurons - 1) // 2)
        if given_factors is None:
            if non_zero_init:
                initial_factors = torch.randn(num_factors, dtype=torch.float32)
            else:
                initial_factors = torch.zeros(num_factors, dtype=torch.float32)
        else:
            initial_factors = given_factors.clone().detach().requires_grad_(True)
        
        self.factors = nn.Parameter(initial_factors)
        self.to(self.device)

        # Lazily materialize all 2^n binary states only when needed and n_neurons <= 20
        self._all_words_tensor = None
        self._cached_probs = None

    @property
    def all_words_tensor(self):
        """
        Lazily constructs and caches all 2^n binary states for n_neurons <= 20.
        """
        if self.size > 20:
            raise RuntimeError(
                f"Exact 2^N state enumeration (all_words_tensor) is disabled for "
                f"n_neurons={self.size} (> 20) to prevent OOM. Use MCMC/Gibbs methods instead."
            )
        target_device = self.factors.device
        target_dtype = self.factors.dtype
        if (
            self._all_words_tensor is None
            or self._all_words_tensor.device != target_device
            or self._all_words_tensor.dtype != target_dtype
        ):
            states = torch.arange(1 << self.size, device=target_device, dtype=torch.long)
            bits = torch.arange(self.size - 1, -1, -1, device=target_device)
            self._all_words_tensor = ((states.unsqueeze(1) >> bits) & 1).to(target_dtype)
        return self._all_words_tensor

        
    def get_empirical_marginals(self, samples):
        """
        Calculate the empirical marginals (means and pairwise correlations) from the given samples.
        """
        # assumes samples is a 2D tensor of shape (num_samples, num_neurons)
        # we use 1d tensor for means and correlations together
        # first n entries are means, next n*(n-1)/2 entries are correlations
        samples = samples.to(self.device)
        means = torch.mean(samples, dim=0)
        # use X.T @ X to get the correlation matrix, then extract the upper triangle (excluding diagonal)
        correlations = torch.triu(torch.matmul(samples.T, samples) / samples.shape[0], diagonal=1)
        upper_indices = torch.triu_indices(self.size, self.size, offset=1, device=self.device)
        correlations_flat = correlations[upper_indices[0], upper_indices[1]]
        return torch.cat((means, correlations_flat))

    def build_factors_mat(self):
        """
        Build the factors matrix B from the 1D factors tensor.
        Where the diagonal entries are the means-factors and the off-diagonal entries are the correlations-factors.
        The bottom left triangle is filled with zeros, as the matrix is symmetric and we only need the upper triangle for calculations.
        """
        # create a matrix where the diagonal entries are the meansdactors and the off-diagonal entries are the correlations-factors
        B = torch.zeros((self.size, self.size), dtype=self.factors.dtype, device=self.factors.device)
        # fill diagonal with the first n entries of factors
        B[torch.arange(self.size, device=self.factors.device), torch.arange(self.size, device=self.factors.device)] = self.factors[:self.size]
        # fill upper triangle with the remaining entries of factors
        upper_triangle_indices = torch.triu_indices(self.size, self.size, offset=1, device=self.factors.device)
        B[upper_triangle_indices[0], upper_triangle_indices[1]] = self.factors[self.size:]

        return B

    def get_energies(self, samples):
        """
        Calculate the energies for the given samples using the current model parameters (factors).
        The energy of a sample x is given by the quadratic form: E(x) = x^T B x, where B is the factors matrix.
        Which is equivalent to E(x) = sum_i h_i x_i + sum_{i<j} J_{ij} x_i x_j, 
        where h_i are the means-factors and J_{ij} are the correlations-factors.
        """
        # calculate the energies for each sample
        samples = samples.to(self.device)
        B = self.build_factors_mat()
        # calculate energies using the quadratic form: E(x) = x^T B x
        energies = torch.einsum('bi,ij,bj->b', samples, B, samples)
        return energies

    def compute_log_partition_function(self):
        """
        Computes the normalization constanct/partition function Z by summing over all 2^n possible binary states 
        using the + convention: Z = sum_x exp(E(x))
        """

        # Calculate energies for all possible states
        energies = self.get_energies(self.all_words_tensor)
        
        # Sum unnormalized probabilities: Z = sum_x exp(E(x))
        # Using torch.logsumexp is safer for preventing underflow/overflow:
        log_Z = torch.logsumexp(energies, dim=0)

        # cache the probs for future easy use
        self._cached_probs = torch.exp(energies - log_Z).detach()

        return log_Z

    def get_probabilities(self, samples, log_z=None):
        """
        Calculate the probabilities of the given samples under the current model parameters (factors).
        If log_z is provided (e.g. from approximate_z for N > 20), uses it directly instead of
        exact 2^N partition function enumeration.
        """
        # Calculate energies for the given samples
        energies = self.get_energies(samples)
        # Calculate normalization constant Z if not supplied
        log_Z = self.compute_log_partition_function() if log_z is None else log_z
        # Calculate probabilities: P(x) = exp(E(x)) / Z
        probs = torch.exp(energies - log_Z)
        return probs

    def get_marginals(self, use_cached=False):
        """
        Calculate the model's predicted marginals (means and pairwise correlations),
        for all possible binary patterns of n neurons.
        """
        n = self.size

        # if we already calculated probs, no need to do it again
        if use_cached and self._cached_probs is not None:
            probs = self._cached_probs
        else:
            energies = self.get_energies(self.all_words_tensor)
            probs = torch.softmax(energies, dim=0)

        # Compute full second-moment matrix E[x_i x_j] (diagonal is E[x_i^2] = E[x_i])
        second_moments = torch.matmul(self.all_words_tensor.T, self.all_words_tensor * probs.unsqueeze(1))

        # Extract means (diagonal) first, then pairwise correlations (strict upper triangle)
        means = torch.diagonal(second_moments)
        upper_indices = torch.triu_indices(n, n, offset=1, device=self.device)
        correlations = second_moments[upper_indices[0], upper_indices[1]]

        return torch.cat((means, correlations))

    def get_3rd_order_marginals(self, use_cached=False):
        """
        Calculate the model's predicted 3rd-order marginals (triplet correlations <x_i x_j x_k>),
        for all unique triplets i < j < k in the same order as itertools.combinations(range(n), 3).
        """
        n = self.size

        # if we already calculated probs, no need to do it again
        if use_cached and self._cached_probs is not None:
            probs = self._cached_probs
        else:
            energies = self.get_energies(self.all_words_tensor)
            probs = torch.softmax(energies, dim=0)

        # Compute full third-moment tensor E[x_i x_j x_k] = sum_b P(x_b) * x_b,i * x_b,j * x_b,k
        third_moments = torch.einsum('b,bi,bj,bk->ijk', probs, self.all_words_tensor, self.all_words_tensor, self.all_words_tensor)

        # Extract unique triplet correlations (i < j < k)
        triplets = list(itertools.combinations(range(n), 3))
        if len(triplets) == 0:
            return torch.empty(0, dtype=probs.dtype, device=self.device)
        i_idx, j_idx, k_idx = zip(*triplets)
        correlations = third_moments[i_idx, j_idx, k_idx]

        return correlations

    def train_vanilla_sgd(self, samples, lr=0.1, iterations=150):

        
        # Calculate the target empirical marginals once (they don't change during training)
        empirical_marginals_vector = self.get_empirical_marginals(samples)
        
        for it in range(iterations):
            # Calculate the model's predicted marginals for all possible patterns using current parameters
            # get_pairwise_marginals() is already flattened
            n = self.size
            pairwise_marginals = self.get_marginals()            
            # 3. Compute the gradient update: Delta lambda = <f_k>_model - <f_k>_empirical
            # Since we are using PyTorch parameters, we can update them safely with torch.no_grad()
            with torch.no_grad():
                # Gradient ascent step to maximize log-likelihood
                # (Or gradient descent on negative log-likelihood: weights = weights - lr * gradient)
                gradient = empirical_marginals_vector - pairwise_marginals
                
                # Update factors
                self.factors += lr * gradient
                
        # now plot the empirical vs model marginals to see how well the model fits
        # --- 4. Plotting Empirical vs. Model Marginals (Log-Log Scale) ---
        # Convert tensors to CPU and numpy arrays for matplotlib
        emp_np = empirical_marginals_vector.detach().cpu().numpy()
        # calc final model marginals after training
        model_marginals_vector = self.get_marginals()
        model_np = model_marginals_vector.detach().cpu().numpy()
    
        # Split into means (first n elements) and correlations (remaining elements)
        emp_means, model_means = emp_np[:n], model_np[:n]
        emp_corrs, model_corrs = emp_np[n:], model_np[n:]
        if len(emp_corrs) > 5000:
            p_idx = np.linspace(0, len(emp_corrs) - 1, 5000, dtype=int)
            emp_corrs, model_corrs = emp_corrs[p_idx], model_corrs[p_idx]
    
        plt.figure(figsize=(6, 6))
    
        # Scatter plots with different colors
        plt.scatter(emp_means, model_means, color='blue', alpha=0.7, label='Means (<x_i>)')
        plt.scatter(emp_corrs, model_corrs, color='orange', alpha=0.5, label='Correlations (<x_i x_j>)')
    
        # Draw the Identity line (y = x) for perfect prediction reference
        min_val = min(emp_np.min(), model_np.min())
        max_val = max(emp_np.max(), model_np.max())
        plt.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', label='Identity Line (Perfect)')
    
        # Set axes to log scale
        plt.xscale('log')
        plt.yscale('log')
        # Labels and formatting
        plt.xlabel('Empirical Marginals')
        plt.ylabel('Model Predicted Marginals')
        plt.title('Pairwise ME Model: Empirical vs. Predicted Marginals')
        plt.legend()
        plt.grid(True, which="both", ls="--", alpha=0.5)
    
        plt.show()


    def forward(self, samples):
        """
        Forward pass of the model. Given a batch of samples, compute their average probabilities under the model.
        The NLL formula is: NLL = -sum(log(P(x))) / M, where P(x) = exp(E(x)) / Z, and E(x) is the energy of sample x,
        Z is the normalization constant (partition function), and M is the number of samples.
        """
        # Calculate energies for the given samples:
        # notice that the NLL is the same as -mean( E(x_data) ) + log Z
        energies = self.get_energies(samples)
        mean_energies = torch.mean(energies)
        # normalize by the partition function Z
        log_Z = self.compute_log_partition_function()
        # calculate the log probabilities 
        # Since P(x) = exp(E(x)) / Z, we have log(P(x)) = E(x) - log(Z)
        log_probs_mean = mean_energies - log_Z
        # calculate the negative log-likelihood (NLL)
        nll = -log_probs_mean

        return nll

    def train(self, samples, lr=0.05, iterations=400, eval_interval=10):
        """
        Train the model using gradient descent on the negative log-likelihood (NLL) of the data samples.
        Track the loss history and the maximal distance between empirical and model marginals for analysis.

        Returns:
            loss_history: List of NLL values for each iteration.
            marginal_distances: List of maximal distances between empirical and model marginals at evaluation intervals.
            recorded_iterations: List of iteration numbers corresponding to the recorded marginal distances.
        """
        samples = samples.to(self.device)
        optimizer = optim.Adam(self.parameters(), lr=lr)

        # Calculate target empirical marginals once before training
        empirical_marginals = self.get_empirical_marginals(samples)
        # save the loss history and marginal distances for future plotting
        loss_history = []
        marginal_distances = []
        recorded_iterations = []
        
        for it in range(iterations):
            optimizer.zero_grad()
            # compute the loss: negative log-likelihood (NLL) for the current batch of samples
            nll = self.forward(samples)
            loss_history.append(nll.item()) # record the loss value for this iteration

            # compute gradients with backpropagation with respect to the model parameters (factors)
            nll.backward()
            # update the model parameters using the optimizer
            optimizer.step()

            # Periodically evaluate distance to empirical marginals to save compute time
            if (it + 1) % eval_interval == 0 or it == 0:
                with torch.no_grad():
                    model_marginals = self.get_marginals(use_cached=False)
                    # Example distance metric: max absolute difference between empirical and model marginals
                    distance = torch.max(torch.abs(empirical_marginals - model_marginals)).item()
                    marginal_distances.append(distance)
                    recorded_iterations.append(it + 1)

        return loss_history, marginal_distances, recorded_iterations

    def get_symmetric_weights(self):
        """
        Returns biases h (size N) and symmetric coupling matrix J_sym (size N x N)
        with zeros on the diagonal.
        """
        n = self.size
        h = self.factors[:n]
        J_sym = torch.zeros((n, n), dtype=self.factors.dtype, device=self.factors.device)
        upper_idx = torch.triu_indices(n, n, offset=1, device=self.factors.device)
        J_sym[upper_idx[0], upper_idx[1]] = self.factors[n:]
        J_sym[upper_idx[1], upper_idx[0]] = self.factors[n:]
        return h, J_sym

    def mcmc_step(self, sampler_state, bit_to_flip,
                  h=None, J_sym=None):
        """
        Conducts one mcmc step in sampling a new spiking vector.
        1. Calculate the current sampler state energy
        2. Change the state of the sample by flipping one bit
        3. Calculate the suggested sampler state energy
        4. Calculate the acceptance ratio of the new suggested state
        5. Generate a random number from a uniform distribution between 0 and 1
        6. If the random number is smaller than the acceptance ratio, then accept the new suggested state.
           If the random number is higher than then the acceptance ratio, then reject the suggested state.
        Returns the new sampler state

        Note: Instaed of calculating the full energies for each new sample,
            we can calculate the energy difference between the current and proposed state using the h and J_sym matrices.
        """
        if h is None or J_sym is None:
            # get the symmetric weights (biases and couplings) from the model parameters
            h, J_sym = self.get_symmetric_weights()

        abs_energy_diff =  h[bit_to_flip] + torch.dot(J_sym[bit_to_flip], sampler_state)
        delta_x = 1.0 - 2.0 * sampler_state[bit_to_flip]
        energy_diff = delta_x * abs_energy_diff

        acceptance_ratio = torch.exp(energy_diff)

        if torch.rand((), device=sampler_state.device, dtype=acceptance_ratio.dtype) <= acceptance_ratio:
            sampler_state[bit_to_flip] = 1 - sampler_state[bit_to_flip]

        return sampler_state

        # # sampler_state is a vector of 1d tensor of the spikes, we can get its energy
        # # using get_energies or simply calculating
        # current_state = sampler_state.clone()
        # # Flip the required bit
        # proposed_state = current_state.clone()
        # proposed_state[bit_to_flip] = 1 - proposed_state[bit_to_flip]

        # # Calculate the states energy
        # both_states = torch.stack([current_state, proposed_state])
        # energies = self.get_energies(both_states)
        # current_energy, proposed_energy = energies[0], energies[1]

        # # calc acceptance ratio exp(E[new]-E[old]) = alpha
        # acceptance_ratio = torch.exp(proposed_energy - current_energy)

        # roll a random u=[0,1] and check if u<=alpha to accept or not
        # random_value = torch.rand((), device=acceptance_ratio.device, dtype=acceptance_ratio.dtype)
        # if random_value <= acceptance_ratio:
        #     current_state = proposed_state

        # return the new (or unchanged) sampler state
        # return current_state

    def generate_mcmc_samples(self, n_samples, burnin=None, separation=None):
        if burnin is None:
            burnin = self.size
        if separation is None:
            separation = self.size

        h, J_sym = self.get_symmetric_weights()

        # first burnin steps won't be saved,
        # and we do n_samples*separation steps, saving only every separation step
        
        # create an empty tensor for samples:
        samples = torch.empty((n_samples, self.size), dtype=self.factors.dtype, device=self.factors.device)
        sampler_state = torch.randint(0, 2, (self.size,), device=self.factors.device).to(self.factors.dtype)

        # Run burn-in transitions without saving their states.
        for _ in range(burnin):
            bit_to_flip = torch.randint(self.size, (), device=self.factors.device).item()
            sampler_state = self.mcmc_step(sampler_state, bit_to_flip,
                                            h=h, J_sym=J_sym)

        # Advance by `separation` transitions between saved samples.
        for sample_idx in range(n_samples):
            for _ in range(separation):
                # flip a random bit in the sampler state
                bit_to_flip = torch.randint(self.size, (), device=self.factors.device).item()
                # update the sampler state using the MCMC step (might accept or reject the new state)
                sampler_state = self.mcmc_step(sampler_state, bit_to_flip,
                                                h=h, J_sym=J_sym)
            samples[sample_idx] = sampler_state

        return samples


    def mcmc_step_batched(self, sampler_states, h=None, J_sym=None):
        """
        Conducts one MCMC step for multiple chains in parallel using batched operations."""
        if h is None or J_sym is None:
            # get the symmetric weights (biases and couplings) from the model parameters
            h, J_sym = self.get_symmetric_weights()

        # select the bits to flip for each chain
        n_chains = sampler_states.shape[0]
        bits_to_flip = torch.randint(0, self.size, (n_chains,), device=self.factors.device)

        # calculate the energy differences for all chains in parallel
        # Elementwise multiply and sum across neurons: shape (n_chains,)
        abs_energy_diffs = h[bits_to_flip] + torch.einsum('bi,bi->b', J_sym[bits_to_flip], sampler_states)
        delta_x = 1.0 - 2.0 * sampler_states[torch.arange(n_chains, device=self.factors.device), bits_to_flip]
        energy_diffs = delta_x * abs_energy_diffs

        acceptance_ratios = torch.exp(energy_diffs)
        acceptance_mask = torch.rand(n_chains, device=self.factors.device) <= acceptance_ratios

        # flip only the accepted chains
        accepted_indices = torch.nonzero(acceptance_mask).flatten()
        accepted_bits = bits_to_flip[accepted_indices]
        sampler_states[accepted_indices, accepted_bits] = 1 - sampler_states[accepted_indices, accepted_bits]
        
        return sampler_states

    def generate_mcmc_samples_batched(self, n_samples, burnin=300, separation=10,
                                      samples_per_batch=25,
                                      init_states=None,
                                      return_last_states=False):
        """
        Generates samples from the pairwise model using batched MCMC (Gibbs sampling).
        This version is optimized for generating multiple samples in a batch.

        Args:
            n_samples: Number of samples to generate.
            burnin: Number of initial samples to discard (burn-in period).
            separation: Interval for thinning the chain (keep every 'separation'-th sample).
            init_states: Initial states for the sampler.
            return_last_states: If True, return the last states of the sampler.
            samples_per_batch: Number of samples to generate in each batch.

        Returns:
            samples: A tensor of shape (n_samples, self.size) containing the generated samples.
        """
        if burnin is None:
            burnin = 15 * self.size
        if separation is None:
            separation = self.size

        h, J_sym = self.get_symmetric_weights()

        # calculate number of chains needed to generate n_samples with the given samples_per_batch
        n_chains = (n_samples + samples_per_batch - 1) // samples_per_batch

        if init_states is not None:
            sampler_states = init_states
        else:
            # initalize sampler state for all chains
            sampler_states = torch.randint(0, 2, (n_chains, self.size),
                                            device=self.factors.device).to(self.factors.dtype)
        
        # Run burn-in transitions without saving their states.
        for _ in range(burnin):
            sampler_states = self.mcmc_step_batched(sampler_states,
                                                    h, J_sym)

        # For speed, we store in a 3d tensor and then flatten to 2d
        # [samples_per_batch, n_chains, n_neurons]
        collected = torch.empty((samples_per_batch, n_chains, self.size),
                                dtype=self.factors.dtype, device=self.factors.device)

        for sample_idx in range(samples_per_batch):
            for _ in range(separation):
                sampler_states = self.mcmc_step_batched(sampler_states,
                                                        h, J_sym)
            # Store the current states of all chains
            collected[sample_idx] = sampler_states

        # flatten the tensor to get the final samples, and trim to n_samples
        # [samples_per_batch, n_chains, n_neurons] -> [n_samples, n_neurons]
        samples = collected.permute(1, 0, 2).reshape(-1, self.size)[:n_samples]
        
        if return_last_states:
            return samples, sampler_states
        return samples

    def mcmc_step_numpy(self, sampler_state, bit_to_flip, h, J_sym):
        """
        Conducts one MCMC step using NumPy arrays to eliminate PyTorch scalar dispatch overhead.
        
        Args:
            sampler_state: 1D np.ndarray of shape (size,) containing binary states {0.0, 1.0}.
            bit_to_flip: Integer index of the neuron to propose flipping.
            h: 1D np.ndarray of shape (size,) representing biases.
            J_sym: 2D symmetric np.ndarray of shape (size, size) representing pairwise couplings.
        
        Returns:
            sampler_state: The updated 1D np.ndarray state.
        """
        abs_energy_diff = h[bit_to_flip] + np.dot(J_sym[bit_to_flip], sampler_state)
        delta_x = 1.0 - 2.0 * sampler_state[bit_to_flip]
        energy_diff = delta_x * abs_energy_diff

        acceptance_ratio = np.exp(energy_diff)

        if np.random.rand() <= acceptance_ratio:
            sampler_state[bit_to_flip] = 1.0 - sampler_state[bit_to_flip]

        return sampler_state

    def generate_mcmc_samples_numpy(self, n_samples, burnin=None, separation=None):
        """
        Fast single-chain MCMC sampler using NumPy internally to avoid PyTorch framework overhead.
        Returns a PyTorch tensor on the model's device matching generate_mcmc_samples.
        """
        if burnin is None:
            burnin = self.size
        if separation is None:
            separation = self.size

        # Precompute weights and convert to NumPy once
        h_th, J_sym_th = self.get_symmetric_weights()
        h = h_th.detach().cpu().numpy()
        J_sym = J_sym_th.detach().cpu().numpy()

        samples = np.empty((n_samples, self.size), dtype=np.float32)
        sampler_state = np.random.randint(0, 2, size=self.size).astype(np.float32)

        # Run burn-in transitions without saving
        for _ in range(burnin):
            bit_to_flip = np.random.randint(self.size)
            sampler_state = self.mcmc_step_numpy(sampler_state, bit_to_flip, h, J_sym)

        # Advance by separation transitions between saved samples
        for sample_idx in range(n_samples):
            for _ in range(separation):
                bit_to_flip = np.random.randint(self.size)
                sampler_state = self.mcmc_step_numpy(sampler_state, bit_to_flip, h, J_sym)
            samples[sample_idx] = sampler_state

        return torch.from_numpy(samples).to(device=self.device, dtype=self.factors.dtype)

    def gibbs_step_batched(self, sampler_states, h=None, J_sym=None):
        """
        Conducts one Gibbs sampling step for multiple chains in parallel using batched operations.
        This is a special case of MCMC where we update each neuron sequentially based on the conditional distribution.
        """
        if h is None or J_sym is None:
            h, J_sym = self.get_symmetric_weights()

        n_chains = sampler_states.shape[0]
        # random neuron order for the chains to update in this step:
        neuron_order = torch.randperm(self.size, device=self.factors.device)

        for neuron_idx in neuron_order:
            # Calculate the conditional probability for each chain
            i_energy = h[neuron_idx] + sampler_states @ J_sym[:, neuron_idx]
            probs = torch.sigmoid(i_energy)
            # Sample new states for this neuron across all chains
            sampler_states[:, neuron_idx] = (
                torch.rand(n_chains, device=self.factors.device) < probs).to(self.factors.dtype)
            

        return sampler_states

    def generate_gibbs_samples_batched(self, n_samples, burnin=30, separation=1,
                                       samples_per_batch=10,
                                       init_states=None,
                                       return_last_states=False):
        """
        Generates samples from the pairwise model using batched Gibbs sampling.
        Args:
            n_samples: Number of samples to generate.
            burnin: Number of initial samples to discard (burn-in period).
            separation: Interval for thinning the chain (keep every 'separation'-th sample).
        Returns:
            samples: A tensor of shape (n_samples, self.size) containing the generated samples.
        Note that burnin and separation are typically smaller for Gibbs sampling due to faster mixing,
        because each gibbs step is a full sweep over all neurons, while MCMC steps only flip one neuron at a time.
        """
        if burnin is None:
            burnin = 30
        if separation is None:
            separation = 2

        if samples_per_batch is None:
            samples_per_batch = 10
        h, J_sym = self.get_symmetric_weights()

        # calculate number of chains needed to generate n_samples with the given separation
        n_chains = (n_samples + samples_per_batch - 1) // samples_per_batch

        if init_states is not None:
            sampler_states = init_states
        else:
            # initalize sampler state for all chains
            sampler_states = torch.randint(0, 2, (n_chains, self.size),
                                            device=self.factors.device).to(self.factors.dtype)
        
        # Run burn-in transitions without saving their states.
        for _ in range(burnin):
            sampler_states = self.gibbs_step_batched(sampler_states,
                                                     h, J_sym)

        # For speed, we store in a 3d tensor and then flatten to 2d
        # [samples_per_batch, n_chains, n_neurons]
        collected = torch.empty((samples_per_batch, n_chains, self.size),
                                dtype=self.factors.dtype, device=self.factors.device)

        for sample_idx in range(samples_per_batch):
            for _ in range(separation):
                sampler_states = self.gibbs_step_batched(sampler_states,
                                                                     h, J_sym)
            # Store the current states of all chains
            collected[sample_idx] = sampler_states

        # flatten the tensor to get the final samples, and trim to n_samples
        # [samples_per_batch, n_chains, n_neurons] -> [n_samples, n_neurons]
        samples = collected.permute(1, 0, 2).reshape(-1, self.size)[:n_samples]

        if return_last_states:
            return samples, sampler_states
        return samples


    def train_regularized(self, samples, lr=0.05, iterations=400, eval_interval=10,
                          std_factor=0.1,
                          l1_lambda=0):
        """
        Train the model using gradient descent on the negative log-likelihood (NLL) of the data samples.
        A stopping condition is reaching within std_factor*[data's std] to the data'a marginals.
        Track the loss history and the maximal distance between empirical and model marginals for analysis.

        Returns:
            loss_history: List of NLL values for each iteration.
            marginal_distances: List of maximal distances between empirical and model marginals at evaluation intervals.
            recorded_iterations: List of iteration numbers corresponding to the recorded marginal distances.
        """
        samples = samples.to(self.device)
        optimizer = optim.Adam(self.parameters(), lr=lr)

        # Calculate target empirical marginals once before training
        empirical_marginals = self.get_empirical_marginals(samples)
        # Calc the noise floor 
        n_samples = samples.shape[0]
        # std = marginal * (1-marginal) because they're bernoulis eventually
        safe_marginals = torch.clamp(empirical_marginals, min=1.0 / n_samples, max=1.0 - (1.0 / n_samples))  # prevent from 0 std
        marginal_stds = torch.sqrt(
            safe_marginals * (1-safe_marginals) / n_samples) 

        # save the loss history and marginal distances for future plotting
        loss_history = []
        marginal_distances = []
        recorded_iterations = []
        
        for it in range(iterations):
            optimizer.zero_grad()
            # compute the loss: negative log-likelihood (NLL) for the current batch of samples
            nll = self.forward(samples)
            # check if we hit stopping condition
            model_marginals = self.get_marginals(use_cached=True)
            # evaluate the error for the std regularization:
            # check if |<empirical_marginals> - <model's>| <= std_factor * std
            errors = torch.abs(empirical_marginals - model_marginals)     

            # Method 1 regularization:
            # Stop if all errors are less than std_factor * std
            if torch.all(errors <= std_factor * marginal_stds):
                break  # finish training loop
            # Method 2:
            # Sum of squared standardized errors across all K features
            # checks the squared sum if it's less than number of features,
            # since we expect each error to be around 1 std (so K features is K)
            # chi2 = torch.sum(((empirical_marginals - model_marginals) / marginal_stds) ** 2)
            # if chi2 <= std_factor * len(empirical_marginals):  # len is K_features
            #     break            

            loss_history.append(nll.item()) # record the loss value for this iteration

            # compute regularization factor L1 (Lasso) only on the J
            j_vals = self.factors[self.size:]
            l1_loss = l1_lambda * torch.sum(torch.abs(j_vals))

            total_loss = nll + l1_loss
            # compute gradients with backpropagation with respect to the model parameters (factors)
            total_loss.backward()
            # update the model parameters using the optimizer
            optimizer.step()

            # Periodically evaluate distance to empirical marginals to save compute time
            if (it + 1) % eval_interval == 0 or it == 0:
                with torch.no_grad():
                    # Track the matrics
                    # Example distance metric: max absolute difference between empirical and model marginals
                    distance = torch.max(errors).item()
                    marginal_distances.append(distance)
                    recorded_iterations.append(it + 1)
                    

        return loss_history, marginal_distances, recorded_iterations


    def train_mcmc(self, samples, lr=0.05, iterations=1200, eval_interval=10,
                          std_factor=2.0,
                          l1_lambda=0,
                          mcmc_n_samples=5000,
                          mcmc_burnin=None, mcmc_separation=None, mcmc_samples_per_batch=10,
                          progressive_sampling=False,
                          use_gibbs=False,
                          min_fraction=0.95,
                          min_fraction_means=0.98,
                          init_from_independent=True,
                          min_chains=100):
        """
        Train the model using gradient descent on the negative log-likelihood (NLL) of the data samples.
        Instead of computing the NLL directly, we use MCMC to sample from the model and compute the gradients.
        The model is updated using the computed gradients.
        A stopping condition is reaching within std_factor*[data's std] to the data'a marginals.
        Track the loss history and the maximal distance between empirical and model marginals for analysis.

        Returns:
            loss_history: List of NLL values for each iteration.
            marginal_distances: List of maximal distances between empirical and model marginals at evaluation intervals.
            recorded_iterations: List of iteration numbers corresponding to the recorded marginal distances.
        """
        
        if mcmc_burnin is None and not use_gibbs:
            mcmc_burnin = 15 * self.size

        samples = samples.to(self.device)
        if init_from_independent:
            # Initialize biases h to the closed-form independent MaxEnt solution and J = 0
            with torch.no_grad():
                probs = torch.mean(samples, dim=0)
                eps = 1.0 / (2.0 * samples.shape[0])
                probs_safe = torch.clamp(probs, min=eps, max=1.0 - eps)
                h_init = torch.log(probs_safe) - torch.log(1.0 - probs_safe)
                self.factors[:self.size].copy_(h_init)
                self.factors[self.size:].zero_()

        if mcmc_n_samples is None:
            mcmc_n_samples = min(2 * samples.shape[0], 40000)
        optimizer = optim.Adam(self.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3, min_lr=0.001
        )

        # Scale n_chains with a floor of `min_chains` and cap sequential samples per chain,
        # matching RPModel.train_gibbs (parallel chains on GPU, capped at 40,000 total samples).
        n_chains = max(
            int(min_chains),
            (mcmc_n_samples + mcmc_samples_per_batch - 1) // mcmc_samples_per_batch,
        )
        mcmc_samples_per_batch = (mcmc_n_samples + n_chains - 1) // n_chains
        effective_mcmc_samples = n_chains * mcmc_samples_per_batch

        # Calculate target empirical marginals once before training
        empirical_marginals = self.get_empirical_marginals(samples)
        # Calc the noise floor 
        n_samples = samples.shape[0]
        # std = marginal * (1-marginal) because they're bernoulis eventually
        safe_marginals = torch.clamp(empirical_marginals, min=1.0 / n_samples, max=1.0 - (1.0 / n_samples))  # prevent from 0 std
        marginal_stds = torch.sqrt(
            safe_marginals * (1 - safe_marginals) * (1.0 / n_samples + 1.0 / effective_mcmc_samples))

        # if progressive_sampling is True, we will increase the number of MCMC samples over iterations
        if progressive_sampling:
            current_samples_per_batch = 1
        else:
            current_samples_per_batch = mcmc_samples_per_batch

        # save the loss history and marginal distances for future plotting
        loss_history = []
        marginal_distances = []
        recorded_iterations = []

        persistent_states = None  # for persistent MCMC chains across iterations
        recent_errors = []

        best_stage_err, bad_evals = float('inf'), 0  # for learning rate scheduler
        
        for it in range(iterations):
            optimizer.zero_grad()
            # instead of computing the nll to derive the gradients, 
            # we can use MCMC to sample from the model and compute the gradients directly

            current_n_samples = current_samples_per_batch * n_chains


            with torch.no_grad():
                # do massive burnin only on the first iteration, then use persistent chains for subsequent iterations
                current_burnin = mcmc_burnin if persistent_states is None else 2

                # Generate samples from the current model using MCMC
                if use_gibbs:
                    mcmc_samples, persistent_states = self.generate_gibbs_samples_batched(
                        n_samples=current_n_samples,
                        burnin=current_burnin,
                        separation=mcmc_separation,
                        samples_per_batch=current_samples_per_batch,
                        init_states=persistent_states,
                        return_last_states=True
                    )
                else:
                    mcmc_samples, persistent_states = self.generate_mcmc_samples_batched(
                                        n_samples=current_n_samples,
                                        burnin=current_burnin,
                                        separation=mcmc_separation,
                                        samples_per_batch=current_samples_per_batch,
                                        init_states=persistent_states,
                                        return_last_states=True
                                    )
                # Calculate the model's predicted marginals from the MCMC samples
                model_marginals = self.get_empirical_marginals(mcmc_samples)

                # evaluate the error for the std regularization:
                # check if |<empirical_marginals> - <model's>| <= std_factor * std
                errors = torch.abs(empirical_marginals - model_marginals) 

                # Calculate the current stds of the marginal, since the number of MCMC samples is changing,
                # we need to recalc the stds each iteration.
                # We use them as steps to increase the number of MCMC samples per batch if the errors manage to be smaller than the stds,
                # which means we are close to the best we can do given current number of samples.
                current_stds = torch.sqrt(safe_marginals * (1 - safe_marginals) * (1.0 / n_samples + 1.0 / current_n_samples))  

                # Method 1 regularization:
                # Stop if all errors are less than std_factor * std
                
                if current_samples_per_batch < mcmc_samples_per_batch:
                    # check here the mean error for jump condition instead of the max for final convergence
                    if torch.mean(errors) <= 1.2 * torch.mean(current_stds):
                        # increase the number of MCMC samples per batch for the next iteration
                        current_samples_per_batch = min(current_samples_per_batch * 2, mcmc_samples_per_batch)
                        recent_errors.clear()  # reset recent errors since we are changing the number of samples
                        # TODO the plateuau fail safe
                        best_stage_err, bad_evals = float('inf'), 0  # reset the best stage error and bad evals
                        print(f"Iteration {it + 1}: Increasing MCMC samples per batch to {current_samples_per_batch}.")
                # check for early stopping only if the mcmc samples are large enough to be reliable
                # Evaluate means (<x_i>) and pairwise correlations (<x_i x_j>) separately
                # so the ~98% sparse correlations cannot trigger stopping while firing rates are wrong.
                within_tol = (errors <= std_factor * current_stds).float()
                means_ok = within_tol[:self.size].mean().item() >= min_fraction_means
                corrs_ok = (
                    within_tol[self.size:].mean().item() >= min_fraction
                    if self.size < within_tol.numel()
                    else True
                )
                if means_ok and corrs_ok:
                    if current_samples_per_batch < mcmc_samples_per_batch:
                        # increase the number of MCMC samples per batch for the next iteration
                        current_samples_per_batch = min(current_samples_per_batch * 2, mcmc_samples_per_batch)
                        recent_errors.clear()  # reset recent errors since we are changing the number of samples
                        print(f"Iteration {it + 1}: Increasing MCMC samples per batch to {current_samples_per_batch}.")

                        continue  # so no errors when checking lr
                    else:
                        break  # finish training loop

            # Method 2:
            # Sum of squared standardized errors across all K features
            # checks the squared sum if it's less than number of features,
            # since we expect each error to be around 1 std (so K features is K)
            # chi2 = torch.sum(((empirical_marginals - model_marginals) / marginal_stds) ** 2)
            # if chi2 <= std_factor * len(empirical_marginals):  # len is K_features
            #     break            

            # loss_history.append(nll.item()) # record the loss value for this iteration

            # compute regularization factor L1 (Lasso) only on the J
            # j_vals = self.factors[self.size:]
            # l1_loss = l1_lambda * torch.sum(torch.abs(j_vals))

            # total_loss = nll + l1_loss
                # compute gradients: model_marginals - empirical_marginals
                # nll gradients are the negative LL gradients
                ll_gradient = empirical_marginals - model_marginals
                gradient = -ll_gradient  # negative log-likelihood gradient

                # check for L1 regularization
                if l1_lambda > 0:
                    # Apply L1 regularization only to the J values (correlations)
                    gradient[self.size:] += l1_lambda * torch.sign(self.factors[self.size:])

                # Update the model parameters using the optimizer
                self.factors.grad = gradient
                optimizer.step()

                recent_errors.append(torch.mean(errors).item())

                # Periodically evaluate distance to empirical marginals to save compute time
                if (it + 1) % eval_interval == 0 or it == 0:
                    if (it + 1) % eval_interval == 0:
                        avg_err = sum(recent_errors) / len(recent_errors)
                        if current_samples_per_batch >= mcmc_samples_per_batch:
                            # reached the max number of samples per batch, so we can use the average error to adjust the learning rate
                            scheduler.step(avg_err)
                        else:
                            if avg_err < best_stage_err * 0.99:
                                best_stage_err = avg_err
                                bad_evals = 0
                            else:
                                bad_evals+=1
                                if bad_evals >= 2:  # i.e. 20 iteraions
                                    # if we stalled in some plateuau so long,
                                    # we should increase the number of samples per batch to get a better estimate of the marginals
                                    current_samples_per_batch = min(current_samples_per_batch * 2, mcmc_samples_per_batch)
                                    print(f"Iteration {it + 1}: Increasing MCMC samples per batch to {current_samples_per_batch} due to plateau in error.")
                                    best_stage_err, bad_evals = float('inf'), 0  # reset the best stage error and bad evals
                                    recent_errors.clear()  # reset recent errors since we are changing the number of samples
                    recent_errors.clear()

                    # Track the matrics
                    # Example distance metric: max absolute difference between empirical and model marginals
                    distance = torch.max(errors).item()
                    marginal_distances.append(distance)
                    recorded_iterations.append(it + 1)
                    

        return loss_history, marginal_distances, recorded_iterations

    

    def compute_kl_divergence(self, samples):
        """
        Calculates the KL divergence D_KL(P_data || P_model) between the empirical 
        distribution of the given samples and the model's predicted distribution.
        
        D_KL(P_data || P_model) = sum_{x} P_data(x) * log(P_data(x) / P_model(x))
                               = NLL(samples) - H(P_data)
        """
        samples = samples.to(self.device)
        with torch.no_grad():
            # Convert each binary pattern row to a unique integer index in [0, 2^N - 1]
            # to efficiently count empirical pattern frequencies
            powers_of_two = (2 ** torch.arange(self.size - 1, -1, -1, device=samples.device)).to(samples.dtype)
            pattern_indices = torch.matmul(samples, powers_of_two).long()
            
            # Count occurrences of each of the 2^N possible states
            num_states = 2 ** self.size
            counts = torch.bincount(pattern_indices, minlength=num_states).float()
            p_data = counts / samples.shape[0]
            
            # Compute empirical Shannon entropy H(P_data) = -sum P_data(x) * log(P_data(x))
            # Filter strictly positive probabilities to avoid 0 * log(0) = NaN
            nonzero_mask = p_data > 0
            p_data_nonzero = p_data[nonzero_mask]
            empirical_entropy = -torch.sum(p_data_nonzero * torch.log(p_data_nonzero))
            
            # Since D_KL(P_data || P_model) = -H(P_data) - E_data[log P_model(x)],
            # and forward(samples) computes NLL = -E_data[log P_model(x)], we get:
            nll = self.forward(samples)
            kl_div = nll - empirical_entropy
            
        return kl_div.item()

    def compute_explained_information(self, samples):
        """
        Computes I_2, I_N, and the fraction of multi-information explained by the 
        pairwise model (I_2 / I_N) following Schneidman et al. (2006).
        
        Assumes the model has already been trained on `samples` so that S_2 = S[P_model].
        Returns a dictionary with S_1, S_2, S_true, I_2, I_N, and fraction_explained.
        """
        samples = samples.to(self.device)
        with torch.no_grad():
            # 1. Compute S_1: sum of individual neuron entropies (independent model entropy)
            p_i = torch.mean(samples, dim=0)
            # Clamp slightly away from 0 and 1 to avoid 0 * log(0) = NaN
            eps = 1e-12
            p_i_safe = torch.clamp(p_i, min=eps, max=1.0 - eps)
            individual_entropies = -(p_i_safe * torch.log(p_i_safe) + (1.0 - p_i_safe) * torch.log(1.0 - p_i_safe))
            S_1 = torch.sum(individual_entropies)

            # 2. Compute S_2: exact Shannon entropy of the pairwise model S[P_model]
            energies = self.get_energies(self.all_words_tensor)
            log_Z = torch.logsumexp(energies, dim=0)
            log_probs_model = energies - log_Z
            probs_model = torch.exp(log_probs_model)
            S_2 = -torch.sum(probs_model * log_probs_model)

            # 3. Compute S_true: empirical entropy of the observed patterns in `samples`
            powers_of_two = (2 ** torch.arange(self.size - 1, -1, -1, device=samples.device)).to(samples.dtype)
            pattern_indices = torch.matmul(samples, powers_of_two).long()
            counts = torch.bincount(pattern_indices, minlength=2 ** self.size).float()
            p_data = counts / samples.shape[0]
            p_data_nonzero = p_data[p_data > 0]
            S_true = -torch.sum(p_data_nonzero * torch.log(p_data_nonzero))

            # 4. Compute multi-information quantities
            I_N = S_1 - S_true   # Total correlation information of all orders
            I_2 = S_1 - S_2      # Correlation information captured by 2nd-order model
            
            # Guard against division by zero if neurons are completely independent (I_N ~ 0)
            fraction_explained = (I_2 / I_N).item() if I_N.item() > 1e-12 else 1.0

        return {"I_2": I_2, "I_N": I_N}

    def _build_feature_matrix(self, states: torch.Tensor) -> torch.Tensor:
        """
        Converts binary spike patterns (B, N) into the pairwise feature matrix F of shape (B, K),
        where K = N + N*(N-1)/2:
            f(x) = [x_1, ..., x_N,  x_1*x_2, x_1*x_3, ..., x_{N-1}*x_N]
        The column ordering matches self.factors and get_empirical_marginals() exactly.
        """
        states = states.to(device=self.device, dtype=self.factors.dtype)
        # Indices of all unique pairs i < j (same order as build_factors_mat)
        upper_i, upper_j = torch.triu_indices(self.size, self.size, offset=1, device=self.device)
        # Pairwise products x_i * x_j for each sample: shape (B, num_pairs)
        pair_features = states[:, upper_i] * states[:, upper_j]
        # Concatenate 1st-order and 2nd-order features: shape (B, K)
        return torch.cat([states, pair_features], dim=1)

    def compute_probability_confidence_intervals(
        self,
        states: torch.Tensor,
        m_data: int,
        z: float = 1.96,           # 1.96 -> 95% CI, 2.576 -> 99% CI
        m_mcmc: int = None,        # pass e.g. 5000 if trained with MCMC, None if exact
        fisher_samples: int = 10000,
        ridge: float = 1e-6,       # tiny diagonal term so I(theta) is safely invertible
        chunk_size: int = 16384,   # process states in chunks to avoid OOM for N=20 (2^20 states)
    ):
        """
        Computes model probabilities P_model(x) and their (1 - alpha) log-normal
        confidence intervals using Fisher Information + Delta Method in log-space.

        Returns:
            p_model (np.ndarray): Predicted probabilities P_model(x) for `states`
            ci_low  (np.ndarray): Lower CI bound = P_model(x) * exp(-z * sigma_log_p)
            ci_high (np.ndarray): Upper CI bound = P_model(x) * exp(+z * sigma_log_p)
            sigma_log_p (np.ndarray): Std of log P_model(x) for each state
        """
        with torch.no_grad():
            # ------------------------------------------------------------------
            # STEP 1: Estimate Fisher Information I(theta) = Cov_model(f, f)
            #         and expected features mu = E_model[f]
            # ------------------------------------------------------------------
            if self.size <= 12:
                # Exact Fisher Information over all 2^N states (fast & zero MC noise for N <= 12)
                all_states = self.all_words_tensor
                probs_all = self.get_probabilities(all_states)          # shape (2^N,)
                F_all = self._build_feature_matrix(all_states)          # shape (2^N, K)

                # E_model[f] = sum_x P(x) * f(x)
                mu = torch.matmul(probs_all, F_all)                     # shape (K,)
                # Center features: g(x) = f(x) - E_model[f]
                F_centered = F_all - mu.unsqueeze(0)                    # shape (2^N, K)
                # I(theta) = sum_x P(x) * g(x) g(x)^T
                fisher = torch.matmul(F_centered.T, F_centered * probs_all.unsqueeze(1))
            else:
                # For larger N (e.g. N=20), materializing (2^20, 210) would use ~1 GB+.
                # Instead, draw Gibbs samples from the trained model at fixed theta_hat.
                gibbs_s = self.generate_gibbs_samples_batched(
                    n_samples=fisher_samples, burnin=50, separation=2, samples_per_batch=10
                )
                F_samp = self._build_feature_matrix(gibbs_s)            # shape (S, K)
                mu = F_samp.mean(dim=0)                                 # shape (K,)
                F_centered = F_samp - mu.unsqueeze(0)
                # Sample covariance: (1/S) * F_c^T @ F_c
                fisher = torch.matmul(F_centered.T, F_centered) / F_samp.shape[0]

            # ------------------------------------------------------------------
            # STEP 2: Parameter covariance Sigma_theta = scale * I(theta)^{-1}
            # ------------------------------------------------------------------
            # Regularize slightly so near-singular directions don't blow up the inverse
            K = fisher.shape[0]
            fisher_reg = fisher + ridge * torch.eye(K, device=self.device, dtype=fisher.dtype)

            # Use pinv for numerical stability
            fisher_inv = torch.linalg.pinv(fisher_reg)

            # Noise scale: 1/M_data (plus 1/M_mcmc if trained with MCMC sampling noise)
            noise_scale = (1.0 / m_data) + (1.0 / m_mcmc if m_mcmc is not None else 0.0)
            sigma_theta = noise_scale * fisher_inv                      # shape (K, K)

            # ------------------------------------------------------------------
            # STEP 3: Propagate Sigma_theta to log P_model(x) for each state x
            #         Var(log P(x)) = g(x)^T Sigma_theta g(x),  g(x) = f(x) - mu
            # ------------------------------------------------------------------
            n_states = states.shape[0]
            var_log_p = torch.empty(n_states, device=self.device, dtype=self.factors.dtype)

            # Compute in chunks to keep RAM low when n_states is large (e.g. N=20)
            for start in range(0, n_states, chunk_size):
                end = min(start + chunk_size, n_states)
                F_chunk = self._build_feature_matrix(states[start:end]) # shape (B, K)
                g_chunk = F_chunk - mu.unsqueeze(0)                     # sensitivity g(x)

                # Row-wise quadratic form: diag(g @ Sigma_theta @ g^T)
                # Computed efficiently as sum((g @ Sigma_theta) * g, dim=1)
                quad = torch.sum((g_chunk @ sigma_theta) * g_chunk, dim=1)
                # Clamp >= 0 against tiny floating-point negatives (e.g. -1e-12)
                var_log_p[start:end] = torch.clamp(quad, min=0.0)

            sigma_log_p = torch.sqrt(var_log_p)

            # ------------------------------------------------------------------
            # STEP 4: Build log-normal CI in probability space:
            #         [P_model(x) * exp(-z * sigma),  P_model(x) * exp(+z * sigma)]
            # ------------------------------------------------------------------
            p_model = self.get_probabilities(states)
            ci_low = p_model * torch.exp(-z * sigma_log_p)
            ci_high = p_model * torch.exp(z * sigma_log_p)

            return (
                p_model.cpu().numpy(),
                ci_low.cpu().numpy(),
                ci_high.cpu().numpy(),
                sigma_log_p.cpu().numpy(),
            )


    def approximate_z(self, samples=None, k=200, M=500, separation=1):
        """
        Approximates the log partition function log(Z) using Annealed Importance Sampling (AIS).

        Args:
            samples (torch.Tensor, optional): Empirical binary data (M_data, N).
                should be the same data used to fit the model.
                If provided,
                the base distribution P_0 is the true independent MaxEnt model fitted to `samples`
                (matching empirical firing rates <x_i>). If None, falls back to the pairwise
                model's biases h with J=0.
            k (int): Number of intermediate annealing distributions (beta steps from 0 to 1).
            M (int): Number of independent parallel AIS chains (more chains -> tighter SE).
            separation (int): Number of full Gibbs sweeps per intermediate beta step.
        """

        with torch.no_grad():
            ###
            # Step 1 - setup and getting the base distribution (independent MAxEnt model)
            ###
            h, J_sym = self.get_symmetric_weights()
            dtype = self.factors.dtype

            # If samples are provided, we can build an independent MaxEnt model
            # Using the empirical marginals to set the biases h, and J=0 for independence
            if samples is not None:
                samples = samples.to(self.device)
                # construct base independent model P_0(x) = exp(x^T h_0) / Z_0
                probs = torch.mean(samples, dim=0)  # empirical firing rates <x_i>
                # Clamp to avoid log(0) or log(1)
                eps = 1.0 / (2.0 * samples.shape[0])
                probs_safe = torch.clamp(probs, min=eps, max=1.0 - eps)
                # Closed-form independent MaxEnt biases (+ convention):
                # h_0,i = log(p_i / (1 - p_i))
                h_0 = torch.log(probs_safe) - torch.log(1 - probs_safe)
            else:
                # If no samples are provided, we can use the current model's biases h as the base
                # which approximates the independent MaxEnt model (J=0)
                h_0 = h.clone()

            # Calculate the log partition function of the base distribution P_0 from scratch:
            # 1. Z_0 = sum_{x in {0,1}^N} exp(sum_i h_0,i * x_i) = sum_{x_1,...,x_N} prod_i exp(h_0,i * x_i)
            # 2. Factor the sum over each independent neuron: Z_0 = prod_i (sum_{x_i in {0,1}} exp(h_0,i * x_i))
            # 3. Evaluate each 2-term sum (x_i=0 -> 1, x_i=1 -> exp(h_0,i)): Z_0 = prod_i (1 + exp(h_0,i))
            # 4. Take log (turns product into sum): log(Z_0) = sum_i log(1 + exp(h_0,i)) = sum_i softplus(h_0,i)
            log_Z_0 = torch.sum(F.softplus(h_0))

            # Set the annealing schedule: k transition steps (k + 1 points from beta=0 to beta=1)
            betas = torch.linspace(0.0, 1.0, steps=k + 1, device=self.device, dtype=dtype)
            # Prepare the chains: M independent samples from the base distribution P_0
            # Sample from P_0: x_i ~ Bernoulli(p_i) where p_i = exp(h_0,i) / (1 + exp(h_0,i)) = sigmoid(h_0,i)
            probs_0 = torch.sigmoid(h_0)  # N probs
            states = (torch.rand((M, self.size), device=self.device) < probs_0).to(dtype)

            # Initialize accumulated log importance weights for all M chains:
            # In probability space, the AIS weight is a product: w^(r) = prod_{t=1}^k (p_t*(v_t) / p_{t-1}*(v_t))
            # In log-space, this product becomes a sum: log(w^(r)) = sum_{t=1}^k [E_t(v_t) - E_{t-1}(v_t)]
            # Starting a product at w = 1 corresponds to starting a sum at log(w) = log(1) = 0
            log_weights = torch.zeros(M, device=self.device, dtype=dtype)

            ###
            # Step 2 - Annealed Importance Sampling (AIS) loop
            ###
            # There is original formula of Z/Z_0 = E_{v ~ P_0}[w(v)] = (1/M) sum_{r=1}^M w^(r)
            # However it is unstable for large N, so we use annealing to compute in smaller steps
            # where each step is a a small change from p_0 to p_1, p_1 to p_2, ..., p_{k-1} to p_model
            #  Instead of Z/Z_0 directly, we will compute the ratio Z/Z_0 using AIS
            K = len(betas)
            for k in range(1, K):
                beta_prev = betas[k - 1]
                beta_curr = betas[k]
                delta_beta = beta_curr - beta_prev

                # In each step, ln(p_k(x)/p_{k-1}(x)) = (E_{k}(x) - E_{k-1}(x))
                # = delta_beta * (E_model(x) - E_0(x)) 

                # Compute energyy difference E(X) - E_0(X) for all M chains at the current states
                energies_model = self.get_energies(states)  # E(X) for current model
                energies_0 = states @ h_0  # E_0(X) for base independent model
                energy_diff = energies_model - energies_0  # shape (M,)

                # accumulate the log importance weights for each chain
                # because W = prod_{t=1}^K (p_t*(v_t) / p_{t-1}*(v_t)) = exp(sum_{t=1}^k [E_t(v_t) - E_{t-1}(v_t)])
                # so log(W) = sum_{t=1}^k [E_t(v_t) - E_{t-1}(v_t)] = sum_{t=1}^k delta_beta * (E_model(v_t) - E_0(v_t))
                # Update log importance weights: log(w^(r)) += (E(X) - E_0(X)) * delta_beta
                log_weights += delta_beta * energy_diff

                # Now transition the states using Gibbs sampling from the intermediate distribution p_k(x) = exp(beta_k * E_model(x) + (1 - beta_k) * E_0(x)) / Z_k
                # no transition is needed for the last step since we don't need to sample from p_model, we just need the weights
                if k < K - 1:
                    # the k intermediate distribution is a mixture of the model and the base distribution
                    # p_k(x) = exp(beta_k * E_model(x) + (1 - beta_k) * E_0(x)) / Z_k
                    h_k = beta_curr * h + (1 - beta_curr) * h_0
                    J_k = beta_curr * J_sym  # scale the pairwise interactions by beta_k

                    # Gibbs sampling step: sample each neuron conditioned on the others
                    # doing 1 or more sweeps of Gibbs sampling to enter the new distribution p_k(x)
                    for _ in range(separation):
                        states = self.gibbs_step_batched(states, h_k, J_k)

            ###
            # Step 3 - Compute the AIS estimate of log(Z) from the accumulated log weights
            ###
            # log(Z/Z_0) = log(mean(M)) ~= logsumexp(log_weights) - log(M)
            log_Z_ratio = torch.logsumexp(log_weights, dim=0) - torch.log(torch.tensor(M, device=self.device, dtype=dtype))
            log_Z_approx = log_Z_0 + log_Z_ratio

            ###
            # Step 4 - calculate standard error of the log(Z) estimate using the variance of the log weights
            # and the effective sample size (ESS) of the AIS chains
            ###
            # Shift log_weights by their max so shifted_weights = exp(log_weights - max) are in (0, 1]
            # The constant factor exp(-max) cancels out in both the relative SE and ESS_W below.
            max_log_w = torch.max(log_weights)
            shifted_weights = torch.exp(log_weights - max_log_w)

            # Standard error of log(Z) via the Delta Method: SE(log(mean_w)) ~ std(w) / (mean(w) * sqrt(M))
            mean_w = torch.mean(shifted_weights)
            std_w = torch.std(shifted_weights, unbiased=True) if M > 1 else torch.zeros((), device=self.device, dtype=dtype)
            se_log_Z = std_w / (mean_w * torch.sqrt(torch.tensor(M, device=self.device, dtype=dtype)))

            # Weight Effective Sample Size (ESS_W in [1, M]):
            # Equivalent to M / (1 + Var(w) / mean(w)^2), measuring relative weight variance directly.
            # Equals M when all weights are equal (low variance) and 1 when one chain dominates; if small, increase k.
            sum_w = torch.sum(shifted_weights)
            ess_w = (sum_w ** 2) / torch.sum(shifted_weights ** 2)

            ### Step 5 - Return the log partition function estimate, its standard error, and ESS

            return log_Z_approx.item(), se_log_Z.item(), ess_w.item()

##### Ploting Functions #####


    def plot_training_progress(self, loss_history, marginal_distances, recorded_iterations):

        """
        Plots the training loss (every iteration) and the distance between 
        empirical and model marginals (recorded every eval_interval).
        """
        fig, ax1 = plt.subplots(figsize=(8, 5))

        # Plot NLL Loss on the primary y-axis
        color = 'tab:blue'
        ax1.set_xlabel('Iterations')
        ax1.set_ylabel('NLL Loss', color=color)
        ax1.plot(range(1, len(loss_history) + 1), loss_history, color=color, alpha=0.8, label='NLL Loss')
        ax1.tick_params(axis='y', labelcolor=color)
        ax1.grid(True, which='both', linestyle='--', alpha=0.3)

        # Create a secondary y-axis for the marginal distance
        ax2 = ax1.twinx()  
        color = 'tab:orange'
        ax2.set_ylabel('Marginal Distance (max)', color=color)
        ax2.plot(recorded_iterations, marginal_distances, color=color, marker='o', linestyle='-', label='Marginal Distance')
        ax2.tick_params(axis='y', labelcolor=color)

        ax2.set_yscale('log')  # Set the secondary y-axis to log scale for better visibility of small distances
        ax1.set_yscale('log')  # Set the primary y-axis to log

        plt.title('Pairwise ME Model Training Progress')
        fig.tight_layout()
        from src.paths import PAIRWISE_BASIC_PLOTS_DIR
        PAIRWISE_BASIC_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(PAIRWISE_BASIC_PLOTS_DIR / "Model_training_progress.png"))
        plt.show()


    def plot_statistics_comparison(self, samples):
        """
        Plots the comparison of the means and correlations between 
        the model's distribution and the real samples' distribution
        """
        with torch.no_grad():
            emp_np = self.get_empirical_marginals(samples).detach().cpu().numpy()
            model_np = self.get_marginals().detach().cpu().numpy()

        n = self.size
        emp_means, model_means = emp_np[:n], model_np[:n]
        emp_corrs, model_corrs = emp_np[n:], model_np[n:]
        if len(emp_corrs) > 5000:
            p_idx = np.linspace(0, len(emp_corrs) - 1, 5000, dtype=int)
            emp_corrs, model_corrs = emp_corrs[p_idx], model_corrs[p_idx]

        fig, ax = plt.subplots(figsize=(6, 6))

        # Scatter plots for individual firing rates (means) and pairwise correlations
        ax.scatter(emp_means, model_means, color='tab:blue', alpha=0.85, s=60, label='Means ($\\langle x_i \\rangle$)', zorder=3)
        ax.scatter(emp_corrs, model_corrs, color='tab:orange', alpha=0.85, s=60, label='Pairwise ($\\langle x_i x_j \\rangle$)', zorder=3)

        # Determine bounds for the y = x reference line with a small margin
        all_vals = torch.cat([
            torch.from_numpy(emp_np),
            torch.from_numpy(model_np)
        ])
        min_val, max_val = all_vals.min().item(), all_vals.max().item()
        margin = 0.05 * (max_val - min_val) if max_val > min_val else 0.05
        lims = [max(0.0, min_val - margin), min(1.0, max_val + margin)]

        # Plot y = x reference line
        ax.plot(lims, lims, linestyle='--', color='gray', linewidth=1.5, label='$y = x$', zorder=2)

        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect('equal', adjustable='box')

        ax.set_xlabel('Empirical Statistics (Data)')
        ax.set_ylabel('Predicted Statistics (Model)')
        ax.set_title(f'Empirical vs. Model Marginals (N = {n})')
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend()

        plt.tight_layout()
        from src.paths import PAIRWISE_BASIC_PLOTS_DIR
        PAIRWISE_BASIC_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(PAIRWISE_BASIC_PLOTS_DIR / "marginals_comparison.png"))
        plt.show()


    def plot_comprehensive_summary(
        self,
        samples: torch.Tensor,
        loss_history: list,
        marginal_distances: list,
        recorded_iterations: list,
        true_params=None,
        title=None,
        save_path=None,
        true_samples=None,
        true_probs=None,
        true_model=None,
        true_gibbs_samples=None,
        is_true_distribution=False,
        max_points: int = 5000,
        compare_marginals_to_true: bool = False,
        show: bool = True,
    ):
        """
        Unified 5-panel evaluation dashboard via plotting.plot_model_evaluation_dashboard
        (supports both N <= 20 exact Z and N > 20 AIS/Gibbs).
        """
        from src.plotting import plot_model_evaluation_dashboard
        from src.paths import PAIRWISE_BASIC_PLOTS_DIR
        if save_path is None:
            PAIRWISE_BASIC_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
            save_path = str(PAIRWISE_BASIC_PLOTS_DIR / "comprehensive_model_evaluation.png")

        n = self.size
        samples = samples.to(self.device)
        num_params = n + (n * (n - 1) // 2)

        with torch.no_grad():
            eval_gibbs_n = max(20000, samples.shape[0]) if n > 20 else max(5000, samples.shape[0])
            model_gibbs_samples = self.generate_gibbs_samples_batched(
                n_samples=eval_gibbs_n,
                burnin=50,
                separation=3,
            )

            ais_info_str = ""
            if n <= 20:
                log_z = float(self.compute_log_partition_function().item())
                self.log_z = log_z
                all_words = self.all_words_tensor
            else:
                log_z, se_log_z, _ = self.approximate_z(samples, k=200, M=500)
                self.log_z = log_z
                ais_info_str = f"AIS log(Z): {log_z:.3f} +/- {se_log_z:.3f}"
                all_words = None

            # Resolve true_probs if only true_samples was provided (N <= 20)
            resolved_true_probs = true_probs
            if resolved_true_probs is None and true_samples is not None and n <= 20:
                ts = true_samples.to(self.device)
                powers = (2 ** torch.arange(n - 1, -1, -1, device=self.device)).to(ts.dtype)
                idx_t = torch.matmul(ts, powers).long()
                resolved_true_probs = torch.bincount(idx_t, minlength=1 << n).float() / ts.shape[0]

            # For N > 20 with a known true_model, estimate its log_z via AIS if needed
            get_true_probs_fn = None
            if n > 20 and true_model is not None:
                if getattr(true_model, "log_z", None) is not None:
                    true_lz = true_model.log_z
                elif hasattr(true_model, "estimate_log_z"):
                    true_lz = true_model.estimate_log_z(samples, k=200, M=500)[0]
                else:
                    true_lz = true_model.approximate_z(samples, k=200, M=500)[0]
                    true_model.log_z = true_lz
                get_true_probs_fn = lambda pts: true_model.get_probabilities(pts, log_z=true_lz)

        formatted_save_path = save_path
        if formatted_save_path:
            base, ext = os.path.splitext(formatted_save_path)
            ext = ext if ext else ".png"
            if not base.endswith(f"_{n}") and not base.endswith(f"_N{n}"):
                formatted_save_path = f"{base}_{n}{ext}"

        return plot_model_evaluation_dashboard(
            train_samples=samples,
            model_gibbs_samples=model_gibbs_samples,
            loss_history=loss_history,
            marginal_distances=marginal_distances,
            recorded_iterations=recorded_iterations,
            get_model_probs_fn=lambda pts: self.get_probabilities(pts, log_z=log_z),
            get_model_log_probs_fn=lambda pts: self.get_energies(pts) - log_z,
            model_info_str=f"Pairwise MaxEnt (N = {n}, params = {num_params})",
            true_probs=resolved_true_probs,
            true_gibbs_samples=true_gibbs_samples,
            get_true_probs_fn=get_true_probs_fn,
            all_words_tensor=all_words,
            ais_info_str=ais_info_str,
            loss_label="NLL",
            dist_label="Max Marginal Distance",
            max_points=max_points,
            compare_marginals_to_true=compare_marginals_to_true,
            save_path=formatted_save_path,
            title=title,
            show=show,
        )
        
        

