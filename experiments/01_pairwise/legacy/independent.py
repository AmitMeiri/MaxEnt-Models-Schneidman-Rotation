# a file for the independent model class
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class IndependentMEModel(nn.Module):
    def __init__(self, n_neurons: int):
        super(IndependentMEModel, self).__init__()
        # Initialize alpha parameters for each neuron
        self.size = n_neurons
        self.alphas = nn.Parameter(torch.zeros(n_neurons))
        
    def get_empirical_marginals(self, samples):
        # assumes samples is a 2D tensor of shape (num_samples, num_neurons)
        return torch.mean(samples, dim=0)

    def calculate_factors(self, samples):
        # first calculate the empirical marginals
        empirical_marginals = self.get_empirical_marginals(samples)
        # then calculate the factors (+ convention: h_i = log(p_i) - log(1 - p_i))
        alphas = torch.log(empirical_marginals) - torch.log(1.0 - empirical_marginals)
        self.alphas.data = alphas  # Update the parameters
        return alphas

    def get_marginals(self):
        # Calculate the marginals using the + convention: exp(h_i) / (1 + exp(h_i)) = sigmoid(h_i)
        marginals = torch.sigmoid(self.alphas)
        return marginals

    def get_probabilities(self, samples):
        # Calculate the probabilities of the samples using the + convention: P(x) = exp(x^T h) / Z
        energies = torch.matmul(samples, self.alphas)

        # Normalize: log Z = sum_i log(1 + exp(h_i)) = sum_i softplus(h_i)
        log_Z = torch.sum(F.softplus(self.alphas))
        probabilities = torch.exp(energies - log_Z)
        return probabilities    

