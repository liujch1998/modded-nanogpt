"""Training state that changes per step: schedule application and optimizer stepping."""
import copy
from collections.abc import Callable

import torch

from track_1_short.config import BLOCK_SIZE, HINTS_100B, L2P20, L2P50, TRACK2, USE_HINTS, VIRTUAL_SEQ_CAP
from track_1_short.model.gpt import ForwardScheduleConfig
from track_1_short.ngram_table import NGRAM_ADAM_PERIOD4_START
from track_1_short.optim.anvil import RAIL_ENGAGE_STEP, RAIL_FAST_BETA, RAIL_FAST_WEIGHT, AnvilAndAdam, AnvilBank
from track_1_short.perf.row_prefetch import RowPrefetch
from track_1_short.sampled_softmax import SampledLoss
from track_1_short.schedule import TrainingSchedule, get_rail_beta

# value_embeds' Adam (record #360). It updates on the n-gram table's events (ngram_table.is_update_step:
# every odd step, then every 4th from NGRAM_ADAM_PERIOD4_START); from there one event stands for two, so
# both betas are squared and the weight-decay multiplier doubles, as for the table.
VALUE_EMBED_LR_MUL = 70.0
VALUE_EMBED_BETAS = (0.75, 0.95)
VALUE_EMBED_WD_MUL = 5.0
VALUE_EMBED_WD_MUL_PERIOD4 = 10.0


def value_embed_betas_and_wd_mul(step: int) -> tuple[tuple[float, float], float]:
    if step >= NGRAM_ADAM_PERIOD4_START:
        return (VALUE_EMBED_BETAS[0] ** 2, VALUE_EMBED_BETAS[1] ** 2), VALUE_EMBED_WD_MUL_PERIOD4
    return VALUE_EMBED_BETAS, VALUE_EMBED_WD_MUL


class TrainingManager():
    """
    Manages the AnvilAndAdam for all parameters with explicit ordering.
        1. Scalars are given higher momentum terms to smooth learning @ChrisJMcCormick
        2. Adam optimizers are only stepped on odd steps @classiclarryd
        3. Explicit scatter_order and work_order for communication scheduling (no backward hooks); the
           bank gathers are waited by the caller, right before their first reader (perf/deferred_gathers.py)
        4. ANVIL's fast-rail beta has a linear warmup and cooldown (get_rail_beta); the twin-rail
           blend engages at RAIL_ENGAGE_STEP
        5. Learning rates follow a linear decay schedule
        6. Embed is tied to lm_head until split step (the extension stage), then untied @classiclarryd
        7. The n-gram table is not a model parameter: it has its own row-sparse Adam (NgramTable) on
           its own cadence (ngram_table.is_update_step), from the same base lr, weight decay and eps,
           run inside the optimizer step's comms schedule (RowPrefetch.optimizer_event)
        8. value_embeds is an Adam parameter, but it updates on the n-gram table's cadence, with a
           row-sparse gradient exchange and replica pull (perf/value_embed_pull.py) inside the same
           event; step() itself never sees its gradient. Its betas and wd_mul follow the cadence
           (value_embed_betas_and_wd_mul)
    """
    def __init__(self, model, schedule: TrainingSchedule, bank_update: Callable[[AnvilBank], None]):
        """bank_update: how the optimizer runs each ANVIL bank's update (AnvilBankGraphs.update)."""
        self.model = model
        self.schedule = schedule

        # - Ordering dictates when to launch reduce/reduce_scatter operations
        # - "sharded" parameters use reduce_scatter/all_gather and "replicated" ones use all_reduce
        # - lr_mul and wd_mul are per-parameter learning rate and weight decay multipliers
        self.param_table = {
            "qk_bank":        {"optim": "anvil",   "comms": "sharded",    "adam_betas": None},
            "vo_bank":        {"optim": "anvil",   "comms": "sharded",    "adam_betas": None},
            "mlp_bank":       {"optim": "anvil",   "comms": "sharded",    "adam_betas": None},
            "scalars":        {"optim": "adam",    "comms": "replicated", "adam_betas": [0.9,  0.99], "lr_mul": 5.0,  "wd_mul": 0.0},
            "smear_gate":     {"optim": "adam",    "comms": "replicated", "adam_betas": [0.9,  0.99], "lr_mul": 0.01, "wd_mul": 0.0},
            "ve_gate_bank":   {"optim": "adam",    "comms": "replicated", "adam_betas": [0.9,  0.99]},
            "lm_head":        {"optim": "adam",    "comms": "sharded",    "adam_betas": [0.5,  0.95], "wd_mul": 150.},
            "post_lambdas":   {"optim": "adam",    "comms": "replicated",     "adam_betas": [0.9,  0.95], "lr_mul": 1.0,  "wd_mul": 0.0},
            "resid_lambdas":  {"optim": "adam",    "comms": "replicated",     "adam_betas": [0.9,  0.95], "lr_mul": 5.0,  "wd_mul": 0.0},
            "value_embeds":   {"optim": "adam",    "comms": "sharded",    "adam_betas": list(VALUE_EMBED_BETAS), "lr_mul": VALUE_EMBED_LR_MUL, "wd_mul": VALUE_EMBED_WD_MUL},
            "embed":          {"optim": "adam",    "comms": "sharded",    "adam_betas": [0.5,  0.95], "wd_mul": 150.},
        }

        # ---- MUDD parameter overrides ----
        self.param_table.update({
            "mudd_w1":    {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "lr_mul": 0.25},
            "mudd_w2":    {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "lr_mul": 0.25},
            "mudd_w2g":   {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "lr_mul": 0.25},
            "mudd_b2":    {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "lr_mul": 0.25, "wd_mul": 0.0},
            "mudd_gate_w1": {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "lr_mul": 0.1},
            "mudd_gate_w2": {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "lr_mul": 0.1},
            "mudd_gate_b2": {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "lr_mul": 0.1, "wd_mul": 0.0},
            "_mudd_gate_scale": {"optim": "adam", "comms": "replicated", "adam_betas": [0.9, 0.99], "lr_mul": 0.1, "wd_mul": 0.0},
        })

        # NCCL runs one stream in enqueue order and future.wait() is a stream wait, so scatter_order is
        # the comms schedule (record #360). The replicated params are all-reduced as one flat buffer ahead
        # of all of these (perf/replicated_adam.py); their entries here only name them.
        hints = {}
        if USE_HINTS:
            # The read scales are small scalar tables. Give the much larger
            # offset vectors and gates their own step sizes.
            hints = {"hints.bias": 10.0, "hints.gain": 10.0, "hints.offset": 1.0, "hints.scale": 10.0,
                     "hints.gate": 0.1, "hints.local_offset": 1.0}
            for label, lr_mul in hints.items():
                self.param_table[label] = dict(optim="adam", comms="replicated", adam_betas=(0.9, 0.99),
                                               lr_mul=lr_mul, wd_mul=0.0)
            if HINTS_100B:
                # Fit the vote corrections in a few dozen Adam updates.
                self.param_table["hints.bias"].update(lr_mul=40.0, adam_betas=(0.8, 0.95))
            for label in ("lm_head", "embed"):
                self.param_table[label]["lr_mul"] = 1.22 * 2.15 if HINTS_100B else 1.22
            self.param_table["qk_bank"].update(lr_mul=1.22, wd_mul=1.22)
            for label in ("mudd_w1", "mudd_gate_w1"):
                self.param_table[label]["lr_mul"] *= 2

        if TRACK2:
            # For short runs the attention weights need to move faster than the MLPs.
            # Keep the tied token vectors and value embeddings near initialization.
            self.param_table["hints.bias"]["lr_mul"] = 20.0
            for label, cfg in self.param_table.items():
                if label in ("lm_head", "embed"):
                    scale = 0.324
                elif label == "value_embeds":
                    scale = 0.2875
                elif cfg["optim"] == "anvil":
                    scale = 1.105 if label == "mlp_bank" else 2.08
                    cfg["wd_mul"] = cfg.get("wd_mul", 1.) * 1.5
                elif label.startswith("hints."):
                    scale = 1.0 if label == "hints.bias" else 2.3
                else:
                    scale = 1.15
                cfg["lr_mul"] = 1.1 * scale * cfg.get("lr_mul", 1.)
                if cfg["optim"] == "adam" and label != "value_embeds":
                    # Shorten the moment windows. The value embeddings
                    # already have their own four-step update schedule.
                    cfg["adam_betas"] = tuple(b * b for b in cfg["adam_betas"])

        if L2P50:
            # Adjust the short Track 2 optimizer for a wider model and
            # hundreds of updates. The value embeddings keep their cadence.
            for label, cfg in self.param_table.items():
                if label in ("lm_head", "embed"):
                    factor = 0.93
                elif label.startswith("hints."):
                    factor = 0.45 if label == "hints.bias" else 0.87
                elif cfg["optim"] == "anvil":
                    factor = 1.04
                    cfg["wd_mul"] *= 1.04
                else:
                    factor = 1.75
                cfg["lr_mul"] *= 0.7 * factor
                if cfg["optim"] == "adam" and label != "value_embeds":
                    cfg["adam_betas"] = tuple(b ** 0.44 for b in cfg["adam_betas"])

        if L2P20:
            # Lower the L2p50 update sizes for the wider, longer run.
            # Value embeddings retain their separate update cadence.
            factors = {
                "lm_head": 1.233, "embed": 1.233, "hints.bias": 1.4,
                "qk_bank": 0.82, "vo_bank": 0.85, "mlp_bank": 1.0,
            }
            for label, cfg in self.param_table.items():
                factor = factors.get(label, 1 if label.startswith("hints.") else 0.75)
                cfg["lr_mul"] *= 0.594 * factor
                if cfg["optim"] == "anvil":
                    cfg["wd_mul"] *= 1.168
                elif label != "value_embeds":
                    cfg["adam_betas"] = tuple(beta ** 0.83 for beta in cfg["adam_betas"])

        self.scatter_order = [
            "qk_bank", "vo_bank", "mlp_bank",
            "value_embeds",  # the row-sparse gradient exchanges of both tables (optim/anvil.py SparseUpdate)
            "lm_head", "embed",
            "scalars", "smear_gate", "ve_gate_bank", "post_lambdas", "resid_lambdas",
            "mudd_w1", "mudd_w2", "mudd_w2g", "mudd_b2", "mudd_gate_w1", "mudd_gate_w2", "mudd_gate_b2",
            "_mudd_gate_scale",
        ]
        # work_order is the compute schedule (record #360):
        # - qk_bank and vo_bank first: their gathers are the first ones the next step's fp8 refresh waits
        #   for (perf/deferred_gathers.py), and Phase 3's lm_head wait queues behind only these two
        # - lm_head must complete before embed sync (when tied)
        # - value_embeds: both tables' row-sparse updates, then their row serves, queued ahead of the
        #   mlp_bank gather
        # - the replicated params (one fused update at the first of them), then mlp_bank, the largest
        #   gather, last
        self.scatter_order.extend(hints)
        self.work_order = list(hints) + [
            "qk_bank", "vo_bank", "lm_head", "embed", "value_embeds",
            "scalars", "smear_gate", "ve_gate_bank", "mudd_b2", "mudd_gate_b2", "_mudd_gate_scale",
            "post_lambdas", "resid_lambdas", "mudd_w2", "mudd_w2g", "mudd_gate_w2", "mudd_w1", "mudd_gate_w1",
            "mlp_bank",
        ]

        self.adam_defaults = adam_defaults = dict(
            lr=0.008,
            eps=1e-10,
            weight_decay=0.005,
        )

        anvil_defaults = dict(
            lr=0.023,
            momentum=0.95,      # Nesterov lookahead; get_rail_beta rewrites it every step
            beta2=0.9,          # lane-energy EMA decay for the equalizer
            weight_decay=3.15 if USE_HINTS else 2.25,
        )

        self.optimizer = AnvilAndAdam(
            model.named_parameters(),
            param_table=self.param_table,
            scatter_order=self.scatter_order,
            work_order=self.work_order,
            adam_defaults=adam_defaults,
            anvil_defaults=anvil_defaults,
            bank_update=bank_update,
        )

        # Split embed from lm_head at the extension stage (on an odd step so Adam updates)
        self.split_step = self.schedule.split_step

        self.reset()

    def apply_final_ws_ext(self):
        if L2P20:
            self.ws_short, self.ws_long = 5, 16
        else:
            self.ws_long = self.schedule.ws_post_yarn_ext

    def get_forward_args(self, sampled_loss: SampledLoss | None = None):
        return ForwardScheduleConfig(
            mtp_weights = self.mtp_weights,
            prefix_weight = self.prefix_weight,
            ws_short = self.ws_short * BLOCK_SIZE,
            ws_long = self.ws_long * BLOCK_SIZE,
            # The loader cuts documents longer than VIRTUAL_SEQ_CAP into attention segments.
            train_max_seq_len = min(self.train_max_seq_len, VIRTUAL_SEQ_CAP),
            sampled_loss = sampled_loss,
        )

    def is_adam_step(self, step: int):
        """Adam params are only updated on odd steps."""
        return step % 2 == 1

    def get_transition_steps(self):
        return [start for start, _ in self.schedule.boundaries[1:]]

    def advance_schedule(self, step: int):
        stage, _ = self.schedule.lookup(step)
        old_ws_short = self.ws_short
        self.ws_short, new_ws_long = stage.window_sizes
        if new_ws_long != self.ws_long:
            # Each rotary table follows the window its layers attend over (record #360; the window
            # sizes only change together, at the ws_long changes).
            self.model.yarn_wide.apply(self.ws_long * BLOCK_SIZE, new_ws_long * BLOCK_SIZE)
            for yarn in (self.model.yarn, self.model.yarn_paired_head):
                yarn.apply(old_ws_short * BLOCK_SIZE, self.ws_short * BLOCK_SIZE)

        self.train_max_seq_len = stage.train_max_seq_len
        self.ws_long = new_ws_long
        self.mtp_weights = self.schedule.mtp_weights[step]
        self.prefix_weight = self.schedule.prefix_weights[step]

    def step_optimizers(self, step: int, row_prefetch: RowPrefetch,
                        deferred_labels: frozenset[str]) -> dict[str, torch.futures.Future]:
        """The optimizer step; returns the gathers of `deferred_labels` it left in flight."""
        step_lr = self.schedule.get_lr(step)
        rail_beta = get_rail_beta(step, self.schedule.total_steps)
        # Before the engage step ANVIL reads the fast rail alone, on the scheduled beta.
        if step >= RAIL_ENGAGE_STEP:
            self.optimizer.set_rails(fast_beta=RAIL_FAST_BETA, fast_weight=0.482 if L2P20 else RAIL_FAST_WEIGHT)
        else:
            self.optimizer.set_rails(fast_beta=rail_beta, fast_weight=1.0)
        do_adam = self.is_adam_step(step)

        # Update learning rates and momentum for all params
        for param, p_cfg in self.optimizer.param_cfgs.items():
            p_cfg.lr = p_cfg.initial_lr * step_lr
            if p_cfg.optim == "anvil":
                p_cfg.momentum = rail_beta
            elif p_cfg.label == "value_embeds":
                # By step, not by the run's cadence: warmup (which updates on every Adam step) then
                # compiles the Adam step for both beta pairs.
                p_cfg.adam_betas, p_cfg.wd_mul = value_embed_betas_and_wd_mul(step)

        table_event = row_prefetch.optimizer_event(step, lr=self.adam_defaults["lr"] * step_lr,
                                                   weight_decay=self.adam_defaults["weight_decay"],
                                                   eps=self.adam_defaults["eps"])
        deferred = self.optimizer.step(do_adam=do_adam, sparse_update=table_event, deferred_labels=deferred_labels)

        # At split step: copy lm_head optimizer state to embed and mark as split
        if step == self.split_step:
            self.optimizer.copy_lm_state_to_embed()
        return deferred

    def reset(self, state=None):
        if state is not None:
            self.optimizer.load_state_dict(state)

        # Reset ANVIL velocity/lane state and split_embed state
        self.optimizer.reset()

        stage, _ = self.schedule.lookup(0)
        self.ws_short, self.ws_long = stage.window_sizes
        self.train_max_seq_len = stage.train_max_seq_len
        for yarn in (self.model.yarn, self.model.yarn_paired_head, self.model.yarn_wide):
            yarn.reset()

    def get_state(self):
        return copy.deepcopy(self.optimizer.state_dict())
