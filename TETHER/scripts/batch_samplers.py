import logging
import math
import torch

import numpy as np
from torch.utils.data import Sampler


class LengthGroupedBatchSampler(Sampler):
    """
    Groups samples by length, then shuffles the order of the batches.
    
    Each batch is padded to its longest sample, so grouping by length reduces the amount of
    padding for a given batch on average.

    With align_replicas=True and num_replicas > 1, the ranks get batches of about the same
    length in each step. A DDP step waits for the slowest rank, so without this a rank with a
    short-TF batch idles while another rank runs a long-TF batch.
    """

    def __init__(
        self,
        lengths,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 0,
        num_replicas: int = 1,
        rank: int = 0,
        megabatch_multiplier: int = 64,
        align_replicas: bool = False,
    ):
        self.lengths = np.asarray(lengths) # TF sequence lengths for each TF-DNA edge
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.num_replicas = max(1, int(num_replicas))
        self.rank = int(rank)
        self.align_replicas = bool(align_replicas)
        self.megabatch = self.batch_size * int(megabatch_multiplier)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _build_batches(self):
        # Number of TF-DNA edges in the dataset 
        # (lengths is a 1D array of TF sequence lengths for each edge)
        n = len(self.lengths) 
        
        # Order for shuffled or sequential indices of the dataset
        rng = np.random.default_rng(self.seed + self.epoch)
        order = rng.permutation(n) if self.shuffle else np.arange(n)

        # Sort the indices in each megabatch by length, then split into batches of batch_size
        batches = []
        for start in range(0, n, self.megabatch):
            # Sort the chunk indices by TF protein length
            chunk = order[start : start + self.megabatch]
            chunk = chunk[np.argsort(self.lengths[chunk], kind="stable")]
            
            # Split the sorted chunk into batches of batch_size, and append to the list of batches
            for b in range(0, len(chunk), self.batch_size):
                batches.append(chunk[b : b + self.batch_size].tolist())

        # Distributed training with aligned ranks: sort the batches by their longest TF so each run
        # of num_replicas neighbours (one step) has about the same crop width, then shuffle whole
        # steps so the epoch still mixes short and long TFs
        if self.num_replicas > 1 and self.align_replicas:
            batches.sort(key=lambda batch: self.lengths[batch].max())
            usable = (len(batches) // self.num_replicas) * self.num_replicas
            steps = [batches[i : i + self.num_replicas] for i in range(0, usable, self.num_replicas)]
            if self.shuffle:
                rng.shuffle(steps)
            return [step[self.rank] for step in steps]

        # Shuffle the order of the sorted batches, so that the model sees different batches each epoch
        if self.shuffle:
            rng.shuffle(batches)

        # Split the batches across the ranks for distributed training, if applicable
        # Each rank needs to see the same number of batches for synchronization
        if self.num_replicas > 1:
            usable = (len(batches) // self.num_replicas) * self.num_replicas
            batches = batches[self.rank : usable : self.num_replicas]

        return batches

    def __iter__(self):
        batches = self._build_batches()
        
        self.epoch += 1
        yield from batches

    def __len__(self):
        """Number of batches in an epoch"""
        # Number of TF-DNA edges in the dataset
        n = len(self.lengths)
        
        # Number of batches that fit in the megabatch, plus any remainder that forms a smaller batch
        full, remainder = divmod(n, self.megabatch)
        n_batches = full * (self.megabatch // self.batch_size)
        if remainder:
            n_batches += math.ceil(remainder / self.batch_size)
        if self.num_replicas > 1:
            n_batches = n_batches // self.num_replicas
        return n_batches


class SampleBalancedSampler(Sampler):
    """Draw a source sample, then an edge uniformly inside it (with replacement).

    Without groups, sample s is drawn with probability proportional to
    size_s ** weight_power: 0 (default) gives every sample the same share, 1 gives every
    edge the same share (no balancing), and 0.5 is between the two. With weight_power 0,
    every edge of a small sample is drawn many more times than an edge of a large sample
    (for example 125x for the mm10 distinct-tissue set), which can let the model
    memorize it.

    With groups (one label per dataset, e.g. the tissue), the power applies to the group
    sizes instead: group g gets a share proportional to (sum of its sample sizes) **
    weight_power, and inside a group each sample gets a share proportional to its size,
    so all edges of one group are drawn equally often. Without groups every sample is its
    own group, which gives the per-sample rule above.

    The epoch length is edges_per_epoch if given, else edges_per_sample x the number of
    samples, where edges_per_sample defaults to the size of the smallest sample. That
    default ties the epoch length (and so the validation interval, which sets the
    patience and decay length in steps) to the smallest sample: holding out the
    smallest sample can make epochs 10x longer. Give edges_per_epoch to fix it.

    Avoids torch.multinomial over edges, which caps at 2^24 categories; the multinomial
    below is over samples only.
    """

    def __init__(self, datasets, seed, edges_per_sample=None, edges_per_epoch=None,
                 weight_power=0.0, groups=None):
        # Get the size of each sample's dataset
        self.sizes = torch.tensor([len(d) for d in datasets], dtype=torch.long)
        if groups is None:
            groups = list(range(len(datasets)))
        if len(groups) != len(datasets):
            raise ValueError(f"{len(groups)} groups for {len(datasets)} datasets")

        # Stores where each dataset starts in the concatenated dataset
        self.offsets = torch.cumsum(self.sizes, 0) - self.sizes

        if edges_per_sample is not None and edges_per_epoch is not None:
            raise ValueError("give edges_per_sample or edges_per_epoch, not both")
        if edges_per_epoch is None:
            # Old default: the size of the smallest sample, from every sample
            if edges_per_sample is None:
                edges_per_sample = int(self.sizes.min())
            if edges_per_sample <= 0:
                raise ValueError(f"edges_per_sample must be positive, got {edges_per_sample}")
            edges_per_epoch = edges_per_sample * len(self.sizes)
        if edges_per_epoch <= 0:
            raise ValueError(f"edges_per_epoch must be positive, got {edges_per_epoch}")
        if weight_power < 0:
            raise ValueError(f"weight_power must be nonnegative, got {weight_power}")

        # Total number of edges to draw per epoch
        self.balanced_edges_per_sample = int(edges_per_epoch)
        self.weight_power = float(weight_power)
        # Group share ~ group_size ** power; inside a group, share ~ sample size
        group_ids = {g: i for i, g in enumerate(dict.fromkeys(groups))}
        group_index = torch.tensor([group_ids[g] for g in groups], dtype=torch.long)
        group_sizes = torch.zeros(len(group_ids), dtype=torch.double).index_add_(
            0, group_index, self.sizes.double())
        group_probs = group_sizes ** self.weight_power
        group_probs = group_probs / group_probs.sum()
        self.sample_probs = group_probs[group_index] * self.sizes.double() / group_sizes[group_index]
        self.n_groups = len(group_ids)

        # Generator advances to draw different batches each epoch, but is seeded so
        # that multiple runs will draw the same samples if they use the same seed.
        self.generator = torch.Generator().manual_seed(seed)
        expected = self.sample_probs * self.balanced_edges_per_sample
        logging.info(
            "Sample-balanced epoch: %s edges per epoch from %d samples in %d groups, group "
            "weight size^%g (%s-%s edges per sample per epoch; %s training edges in total)",
            f"{self.balanced_edges_per_sample:,}", len(self.sizes), self.n_groups,
            self.weight_power,
            f"{int(expected.min()):,}", f"{int(expected.max()):,}", f"{int(self.sizes.sum()):,}",
        )

    def __len__(self):
        """Number of samples"""
        return self.balanced_edges_per_sample

    def __iter__(self):
        """
        Yield edge indices of the concatenated dataset, sampled uniformly from each sample.
        """
        # Randomly select a sample for each edge
        if self.weight_power == 0:
            # Equal weights: randint keeps the draws of runs made before weight_power existed
            random_sample_num = torch.randint(
                low=0, high=len(self.sizes),            # Available sample indices to draw from
                size=(self.balanced_edges_per_sample,), # Number of edges to draw
                generator=self.generator
            )
        else:
            random_sample_num = torch.multinomial(
                self.sample_probs, self.balanced_edges_per_sample,
                replacement=True, generator=self.generator,
            )
        
        # For each sample, draw edges from within that sample
        within = (
            # Generate a random float in [0, 1) for each sample (random percent of the dataset)
            # e.g. torch.tensor([0.1, 0.5, 0.9]) for 3 samples
            torch.rand(
                self.balanced_edges_per_sample,
                generator=self.generator, 
                dtype=torch.double
            ) * self.sizes[random_sample_num] # multiplies by the size of the sample e.g. (0.1 * 985 = 98.5, 0.5 * 985 = 492.5, 0.9 * 985 = 886.5)
        ).long() # discards decimal, giving a row index within the sample (e.g. [98, 492, 886])
        
        # Yield one edge index at a time, which is the offset of the sample plus the row index within that sample
        # (dataloader will group these into batches of the specified batch size)
        yield from (self.offsets[random_sample_num] + within).tolist()