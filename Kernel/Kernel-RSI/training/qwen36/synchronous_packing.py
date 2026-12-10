"""Same Swift packing algorithm, without spawning a CUDA-initialized main."""
from swift.dataset.packing import PackingDataset


class SynchronousPackingDataset(PackingDataset):
    def __init__(self, template, dataset, num_proc=1, *, strict=False,
                 load_from_cache_file=True, packing_length=None,
                 packing_num_proc=1, packing_strategy='binpack', **kwargs):
        if num_proc != 1 or packing_num_proc != 1:
            raise ValueError('This path implements exactly one packing worker')
        template.packing = True
        template.padding_free = True
        self.template, self.dataset = template, dataset
        self.num_proc, self.strict = num_proc, strict
        self.load_from_cache_file = load_from_cache_file
        self.packing_strategy = packing_strategy
        self.packing_length = packing_length or template.max_length
        self.packing_num_proc = 1
        self.packed_idx, self.packed_length = [], []
        owner = self

        class Sink:
            def put(self, item):
                rank, sequences, count = item
                if count == -1:
                    return
                owner.packed_idx.extend([[x[0] for x in seq] for seq in sequences])
                owner.packed_length.extend([sum(x[1] for x in seq) for seq in sequences])

        lengths = dataset['lengths']
        PackingDataset.create_packed_idx(0, 0, lengths, Sink(),
                                       self.packing_length, packing_strategy)
        flat = [i for group in self.packed_idx for i in group]
        assert sorted(flat) == list(range(len(dataset)))
        assert all(0 < n <= self.packing_length for n in self.packed_length)
        assert sum(self.packed_length) == sum(lengths)
