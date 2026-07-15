import math
import csv
import os
from copy import deepcopy

import numpy as np
import torch


def parameters_snapshot(module):
    return [p.detach().cpu().clone() for p in module.parameters()]


def any_parameter_changed(before, module, atol=1e-12):
    if before is None:
        return False
    for old, new in zip(before, module.parameters()):
        if not torch.allclose(old, new.detach().cpu(), atol=atol, rtol=0.0):
            return True
    return False


def controller_snapshots(controller):
    if controller is None:
        return {}
    return {
        "actor": [parameters_snapshot(agent.actor) for agent in controller.agents],
        "critic": [parameters_snapshot(agent.critic) for agent in controller.agents],
        "target_actor": [parameters_snapshot(agent.actor_target) for agent in controller.agents],
        "target_critic": [parameters_snapshot(agent.critic_target) for agent in controller.agents],
    }


def controller_changed(snapshots, controller, key):
    if not snapshots or key not in snapshots or controller is None:
        return False
    attr = {
        "actor": "actor",
        "critic": "critic",
        "target_actor": "actor_target",
        "target_critic": "critic_target",
    }[key]
    return any(
        any_parameter_changed(before, getattr(agent, attr))
        for before, agent in zip(snapshots[key], controller.agents)
    )


def grad_norm(parameters):
    total = 0.0
    seen = False
    for param in parameters:
        if param.grad is None:
            continue
        norm = float(param.grad.detach().data.norm(2).cpu())
        total += norm * norm
        seen = True
    return math.sqrt(total) if seen else 0.0


def has_nan_or_inf(values):
    flat = []
    for value in values:
        if isinstance(value, dict):
            flat.extend(value.values())
        elif isinstance(value, (list, tuple, np.ndarray)):
            flat.extend(np.asarray(value, dtype=object).flatten().tolist())
        else:
            flat.append(value)
    for value in flat:
        try:
            arr = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if not np.all(np.isfinite(arr)):
            return True
    return False


def mean_or_zero(values):
    vals = [float(v) for v in values if np.isfinite(float(v))]
    return float(np.mean(vals)) if vals else 0.0


class EpisodeDiagnostics:
    def __init__(self):
        self.reset_episode()

    def reset_episode(self):
        self.actor_losses = []
        self.critic_losses = []
        self.actor_grad_norms = []
        self.critic_grad_norms = []
        self.gnn_grad_norms = []
        self.gnn_losses = []
        self.first_sampling_step = None
        self.nan_or_inf = False
        self.local_executions = 0
        self.associated_edge_executions = 0
        self.collaborative_edge_executions = 0
        self.cloud_executions = 0
        self.successful_migrations = 0
        self.failed_migrations = 0
        self.capacity_rejections = 0
        self.sla_success = []
        self.latencies = []
        self.energies = []
        self.raw_physical_costs = []
        self.scaled_rewards = []
        self.rewards = []
        self.offload_success = []
        self.lambdas = []
        self.lambda_sum_devs = []
        self.noma_tx_power = []
        self.system_compute_power = []
        self.upload_rates = []
        self.trace = None

    def record_losses(self, losses, step):
        if not losses:
            return
        if self.first_sampling_step is None:
            self.first_sampling_step = step
        self.actor_losses.extend(v for k, v in losses.items() if k.endswith("/actor"))
        self.critic_losses.extend(v for k, v in losses.items() if k.endswith("/critic"))
        self.actor_grad_norms.extend(v for k, v in losses.items() if k.endswith("/actor_grad_norm"))
        self.critic_grad_norms.extend(v for k, v in losses.items() if k.endswith("/critic_grad_norm"))
        self.nan_or_inf = self.nan_or_inf or has_nan_or_inf([losses])

    def record_reward_details(self, details):
        for item in details:
            gamma = float(item["gamma"])
            if gamma < 1.0:
                self.local_executions += 1
            if gamma > 0.0:
                destination = item["destination"]
                if destination == "associated_edge":
                    self.associated_edge_executions += 1
                elif destination == "collaborative_edge":
                    self.collaborative_edge_executions += 1
                elif destination == "cloud":
                    self.cloud_executions += 1
            self.sla_success.append(float(item["sla_success"]))
            self.latencies.append(float(item["total_latency"]))
            self.energies.append(float(item["total_energy"]))
            self.raw_physical_costs.append(float(item["raw_physical_cost"]))
            self.scaled_rewards.append(float(item["reward"]))
            self.rewards.append(float(item["reward"]))
            self.upload_rates.append(float(item["upload_rate"]))
            if self.trace is None:
                self.trace = deepcopy(item)
        self.nan_or_inf = self.nan_or_inf or has_nan_or_inf([details])

    def record_noma(self, lambdas, lambda_sums, tx_power, compute_power):
        self.lambdas.extend(float(v) for v in lambdas)
        self.lambda_sum_devs.extend(abs(float(v) - 1.0) for v in lambda_sums)
        self.noma_tx_power.append(float(tx_power))
        self.system_compute_power.append(float(compute_power))
        self.nan_or_inf = self.nan_or_inf or has_nan_or_inf(
            [self.lambdas, self.lambda_sum_devs, self.noma_tx_power, self.system_compute_power]
        )

    def record_gnn_update(self, loss, gnorm):
        self.gnn_losses.append(float(loss))
        self.gnn_grad_norms.append(float(gnorm))
        self.nan_or_inf = self.nan_or_inf or has_nan_or_inf([loss, gnorm])

    def summary(self, buffer_size, exploration, actor_changed, critic_changed,
                target_actor_changed, target_critic_changed, gnn_changed=None):
        min_upload = min(self.upload_rates) if self.upload_rates else 0.0
        max_upload = max(self.upload_rates) if self.upload_rates else 0.0
        upload_rates_ok = all(np.isfinite(v) and v >= 0.0 for v in self.upload_rates)
        return {
            "replay_buffer_size": int(buffer_size),
            "first_sampling_step": self.first_sampling_step,
            "mean_actor_loss": mean_or_zero(self.actor_losses),
            "mean_critic_loss": mean_or_zero(self.critic_losses),
            "actor_grad_norm": mean_or_zero(self.actor_grad_norms),
            "critic_grad_norm": mean_or_zero(self.critic_grad_norms),
            "actor_parameters_changed": bool(actor_changed),
            "critic_parameters_changed": bool(critic_changed),
            "target_actor_parameters_changed": bool(target_actor_changed),
            "target_critic_parameters_changed": bool(target_critic_changed),
            "exploration": float(exploration),
            "nan_or_inf_detected": bool(self.nan_or_inf),
            "gnn_mean_loss": mean_or_zero(self.gnn_losses),
            "gnn_grad_norm": mean_or_zero(self.gnn_grad_norms),
            "gnn_parameters_changed": gnn_changed,
            "local_executions": self.local_executions,
            "associated_edge_executions": self.associated_edge_executions,
            "collaborative_edge_executions": self.collaborative_edge_executions,
            "cloud_executions": self.cloud_executions,
            "successful_service_migrations": self.successful_migrations,
            "failed_service_migrations": self.failed_migrations,
            "capacity_rejections": self.capacity_rejections,
            "sla_success_rate": mean_or_zero(self.sla_success),
            "offload_success_rate": mean_or_zero(self.offload_success),
            "average_latency": mean_or_zero(self.latencies),
            "average_energy": mean_or_zero(self.energies),
            "average_raw_physical_cost": mean_or_zero(self.raw_physical_costs),
            "average_scaled_reward": mean_or_zero(self.scaled_rewards),
            "average_reward": mean_or_zero(self.rewards),
            "min_lambda": min(self.lambdas) if self.lambdas else 0.0,
            "max_lambda": max(self.lambdas) if self.lambdas else 0.0,
            "max_lambda_sum_deviation": max(self.lambda_sum_devs) if self.lambda_sum_devs else 0.0,
            "total_noma_transmission_power": mean_or_zero(self.noma_tx_power),
            "system_computation_power": mean_or_zero(self.system_compute_power),
            "min_upload_rate": min_upload,
            "max_upload_rate": max_upload,
            "upload_rates_finite_nonnegative": bool(upload_rates_ok),
            "trace": self.trace,
        }


def print_episode_diagnostics(label, episode, summary, include_gnn=False):
    print(f"\n  [TRAINING DIAGNOSTICS] {label} episode {episode}")
    ordered_keys = [
        "replay_buffer_size", "first_sampling_step", "mean_actor_loss",
        "mean_critic_loss", "actor_grad_norm", "critic_grad_norm",
        "actor_parameters_changed", "critic_parameters_changed",
        "target_actor_parameters_changed", "target_critic_parameters_changed",
        "exploration", "nan_or_inf_detected",
    ]
    if include_gnn:
        ordered_keys.extend(["gnn_mean_loss", "gnn_grad_norm", "gnn_parameters_changed"])
    ordered_keys.extend([
        "local_executions", "associated_edge_executions",
        "collaborative_edge_executions", "cloud_executions",
        "successful_service_migrations", "failed_service_migrations",
        "capacity_rejections", "sla_success_rate", "offload_success_rate",
        "average_latency", "average_energy", "average_raw_physical_cost",
        "average_scaled_reward", "average_reward",
        "min_lambda", "max_lambda", "max_lambda_sum_deviation",
        "total_noma_transmission_power", "system_computation_power",
        "min_upload_rate", "max_upload_rate", "upload_rates_finite_nonnegative",
    ])
    for key in ordered_keys:
        print(f"     {key}: {summary[key]}")
    trace = summary.get("trace")
    if trace:
        print("     traced_ue_task:")
        trace_keys = [
            "agent_id", "task_size_bytes", "task_size_MB", "cpu_cycles",
            "gamma", "local_fraction", "offloaded_fraction", "destination",
            "noma_lambda", "allocated_transmission_power", "upload_rate",
            "upload_latency", "local_execution_latency",
            "remote_execution_latency", "total_latency", "total_energy",
            "sla_deadline", "raw_physical_cost", "unscaled_reward", "reward",
        ]
        for key in trace_keys:
            print(f"       {key}: {trace[key]}")


def append_episode_diagnostics_csv(path, episode, summary, include_gnn=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = [
        "episode", "replay_buffer_size", "first_sampling_step",
        "mean_actor_loss", "mean_critic_loss", "actor_grad_norm",
        "critic_grad_norm", "actor_parameters_changed",
        "critic_parameters_changed", "target_actor_parameters_changed",
        "target_critic_parameters_changed", "exploration",
        "nan_or_inf_detected", "sla_success_rate", "offload_success_rate",
        "average_latency", "average_energy", "average_raw_physical_cost",
        "average_scaled_reward", "average_reward", "local_executions",
        "associated_edge_executions", "collaborative_edge_executions",
        "cloud_executions", "successful_service_migrations",
        "failed_service_migrations", "capacity_rejections", "min_lambda",
        "max_lambda", "max_lambda_sum_deviation",
        "total_noma_transmission_power", "system_computation_power",
        "min_upload_rate", "max_upload_rate",
        "upload_rates_finite_nonnegative",
    ]
    if include_gnn:
        fields.extend(["gnn_mean_loss", "gnn_grad_norm", "gnn_parameters_changed"])
    row = {"episode": episode}
    row.update({field: summary.get(field) for field in fields if field != "episode"})
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
