import torch


class SharedNoise:
    def __init__(self, device=None):
        self.device = device
        self._cpu = None
        self._dev = None

    def _use_cuda(self):
        return (
            self.device is not None
            and torch.device(self.device).type == "cuda"
            and torch.cuda.is_available()
        )

    def __enter__(self):
        if self._cpu is None:
            self._cpu = torch.random.get_rng_state()
            if self._use_cuda():
                self._dev = torch.cuda.get_rng_state(self.device)
        else:
            torch.random.set_rng_state(self._cpu)
            if self._dev is not None:
                torch.cuda.set_rng_state(self._dev, self.device)
        return self

    def __exit__(self, *exc):
        return False


def _selftest():
    x = torch.zeros(4, 8)
    sn = SharedNoise()
    with sn:
        a_t, a_n = (torch.rand(4), torch.randn_like(x))
    with sn:
        b_t, b_n = (torch.rand(4), torch.randn_like(x))
    assert torch.equal(a_t, b_t) and torch.equal(a_n, b_n), "Paired CPU samples differ"
    c_t = torch.rand(4)
    assert not torch.equal(a_t, c_t), "The CPU random stream failed to advance after the pair"
    sn2 = SharedNoise()
    with sn2:
        d_t = torch.rand(4)
    assert not torch.equal(a_t, d_t), "The next training step reused the noise from the previous step"
    print("CPU check passed. Noise matches within pairs and changes across steps")
    if not torch.cuda.is_available():
        print("GPU unavailable. Skipping the GPU check")
        return
    dev = "cuda"
    xg = torch.zeros(4, 8, device=dev)
    sg = SharedNoise(dev)
    with sg:
        a = torch.randn_like(xg)
    with sg:
        b = torch.randn_like(xg)
    assert torch.equal(a, b), "Paired GPU samples differ"
    c = torch.randn_like(xg)
    assert not torch.equal(a, c), "The GPU random stream failed to advance after the pair"
    sh = SharedNoise()
    with sh:
        e = torch.randn_like(xg)
    with sh:
        f = torch.randn_like(xg)
    assert not torch.equal(e, f), "An unselected GPU had its random stream reset"
    print("GPU check passed. Paired samples match and CPU and GPU streams remain independent")


if __name__ == "__main__":
    _selftest()
