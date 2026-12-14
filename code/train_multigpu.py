"""Train NIQI on all visible GPUs in one process (strict FP32; default: 20k steps, 1536 integration samples).

Same as ``train.py``, except that the point-wise work (motion network, parameter and coil networks,
signal model and the Monte Carlo mean) is split over the GPUs in whole readouts. The first GPU keeps the sampler,
the global random stream, the optimizers and all other loss terms. The other GPUs hold structural copies of the
tiny-cuda-nn networks; each step they receive the current weights through a differentiable ``.to()``, so gradients
flow back to the weights on the first GPU.
"""

from __future__ import annotations

from functools import partial
from types import ModuleType

import torch

from train import TrainingLoss, main


def tcnn_forward(network: torch.nn.Module, inputs: torch.Tensor, *, weights: torch.Tensor) -> torch.Tensor:
    """Run ``tinycudann.Module.forward`` with weights given as an argument instead of ``network.params``."""
    import tinycudann

    n_inputs = inputs.shape[0]
    granularity = int(tinycudann.modules._C.batch_size_granularity())
    n_padded = -(-n_inputs // granularity) * granularity
    if n_padded != n_inputs:
        inputs = torch.nn.functional.pad(inputs, [0, 0, 0, n_padded - n_inputs])
    outputs = tinycudann.modules._module_function.apply(
        network.native_tcnn_module, inputs.float().contiguous(), weights.to(network.dtype).contiguous(),
        network.loss_scale,
    )  # fmt: skip
    return outputs[:n_inputs, : network.n_output_dims]


class MultiGPUTrainingLoss(TrainingLoss):
    """`TrainingLoss` with the point-wise work split over all visible GPUs."""

    def __init__(self, niqi: ModuleType, trainer: object) -> None:
        """Create the replica networks on the other GPUs (see `TrainingLoss`)."""
        import tinycudann

        super().__init__(niqi, trainer)
        self.devices = [torch.device(f'cuda:{index}') for index in range(torch.cuda.device_count())]
        if self.devices[0] != self.device:
            raise ValueError('the trainer must run on cuda:0')
        parameter_settings, coil_settings = trainer.parameter_settings, trainer.csm_settings
        self.replicas = {}
        for device in self.devices[1:]:
            with torch.cuda.device(device):
                networks = (
                    tinycudann.NetworkWithInputEncoding(
                        3, parameter_settings['n_parameters'], parameter_settings['encoding'],
                        parameter_settings['network'],
                    ),
                    tinycudann.NetworkWithInputEncoding(
                        3, coil_settings['n_coils'] * 2, coil_settings['encoding'], coil_settings['network']
                    ),
                )  # fmt: skip
            for network in networks:
                if network.dtype != torch.float32:
                    raise RuntimeError('tiny-cuda-nn networks are not float32; use the FP32 build')
                network.params.requires_grad_(False)  # never trained; weights come from the first GPU
            self.replicas[device] = networks
        self.device_buffers = {device: self.motion_buffers(device) for device in self.devices[1:]}

    @staticmethod
    def device_count() -> int:
        """Return the number of GPUs used."""
        return torch.cuda.device_count()

    def evaluate_points(
        self,
        coordinates: torch.Tensor,
        coil_coordinates: torch.Tensor,
        readout_phase: torch.Tensor,
        inversion_time: torch.Tensor,
        n_mc: int,
        need_prior: bool,
        need_motion_norm: bool,
    ) -> list[dict[str, torch.Tensor]]:
        """Evaluate equal blocks of whole readouts on each GPU; returns one chunk per GPU, in GPU order."""
        n_devices = len(self.devices)
        n_readouts = readout_phase.shape[0]
        if n_readouts % n_devices:
            raise ValueError(f'{n_readouts} readouts cannot be split evenly over {n_devices} GPUs')
        readouts_per_device = n_readouts // n_devices
        points_per_device = readouts_per_device * n_mc
        master_weights = self.master_weights()
        # A copy between GPUs makes both GPUs wait for each other. Copy all weights before any compute is queued;
        # otherwise the GPUs run one after the other.
        device_weights = {
            device: {
                'motion': [weight.to(device) for weight in master_weights['motion']],
                **{key: master_weights[key].to(device) for key in ('parameter', 'coil', 'coil_bias')},
            }
            for device in self.devices[1:]
        }
        chunks = {}
        for index in [*range(1, n_devices), 0]:  # queue the other GPUs first so they overlap with the first one
            device = self.devices[index]
            points = slice(index * points_per_device, (index + 1) * points_per_device)
            readouts = slice(index * readouts_per_device, (index + 1) * readouts_per_device)
            inputs = (coordinates[points], coil_coordinates[points], readout_phase[readouts], inversion_time[readouts])
            if index == 0:
                weights, buffers = master_weights, self.buffers
                parameter_network, coil_network = self.trainer.parameter_model, self.trainer.csm_model.net
            else:
                weights, buffers = device_weights[device], self.device_buffers[device]
                inputs = tuple(tensor.to(device, non_blocking=True) for tensor in inputs)
                parameter_replica, coil_replica = self.replicas[device]
                parameter_network = partial(tcnn_forward, parameter_replica, weights=weights['parameter'])
                coil_network = partial(tcnn_forward, coil_replica, weights=weights['coil'])
            chunks[index] = self.evaluate_chunk(
                device, weights, buffers, parameter_network, coil_network, *inputs, n_mc, need_prior, need_motion_norm
            )
        return [chunks[index] for index in range(n_devices)]

    def corrected_at(self, chunks: list[dict[str, torch.Tensor]], indices: torch.Tensor) -> torch.Tensor:
        """Gather motion-corrected coordinates by global point index from the chunk that holds each point."""
        points_per_device = chunks[0]['corrected'].shape[0]
        owner = torch.div(indices, points_per_device, rounding_mode='floor')
        corrected = None
        for index, chunk in enumerate(chunks):
            local = (indices - index * points_per_device).clamp(0, points_per_device - 1)
            values = chunk['corrected'][local.to(self.devices[index])].to(self.device)
            corrected = values if corrected is None else torch.where((owner == index)[:, None], values, corrected)
        return corrected


if __name__ == '__main__':
    main(MultiGPUTrainingLoss, __doc__)
