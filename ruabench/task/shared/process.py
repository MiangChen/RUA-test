from math import hypot, isfinite, sqrt
from types import SimpleNamespace

from omegaconf import OmegaConf

from ruabench.env.scene.scene_types import configured_entities
from ruabench.task.base import BaseTask as BaseTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus

__all__ = ["ProcessTask"]


class ProcessTask(BaseTask):
    config_fields = frozenset(
        (
            "button_ids",
            "cover_ids",
            "destination_ids",
            "entities",
            "lid_id",
            "parking_id",
            "pickup_jitter_m",
            "process_kind",
            "process_rate",
            "required_dwell_s",
            "source_ids",
            "timeout_s",
            "variant",
            "visual_hz",
            "work_ids",
        )
    )

    def validate_config(self):
        super().validate_config()
        ids = {e["entity_id"] for e in self.config.entities}
        if len(self.config.destination_ids) != len(self.config.work_ids) or any(
            n not in ids
            for n in (
                *self.config.work_ids,
                *self.config.destination_ids,
                *self.config.source_ids,
                *self.config.button_ids,
            )
        ):
            raise ValueError("process IDs must reference matching declared work/destinations")
        if (
            self.config.variant not in (1, 2, 3)
            or not 1 <= self.config.visual_hz <= 500
            or 500 % self.config.visual_hz
        ):
            raise ValueError("invalid process variant/visual frequency")
        if self.config.variant == 3 and not {"blocker", self.config.parking_id} <= ids:
            raise ValueError("obstructed process requires blocker and parking pad")
        if not isfinite(self.config.process_rate):
            raise ValueError("process rate must be finite")

    def create_model(self, seed=0):
        raise NotImplementedError

    def __init__(self, config):
        self.config, self.sampled = config, {}
        self.begin_episode(self.configured_seed)
        self.definitions = configured_entities(self.task_id, self.config.entities)
        self._declared_parameters = (
            {entity.entity_id: entity.parameters for entity in self.definitions}
            if OmegaConf.is_config(config) and OmegaConf.is_readonly(config)
            else {}
        )
        self._declared_vessels = {
            name: parameters.get("liquid_vessel", {})
            for name, parameters in self._declared_parameters.items()
        }
        self._sample_config = config
        if OmegaConf.is_config(config) and OmegaConf.is_readonly(config):
            self._sample_config = SimpleNamespace(
                work_ids=tuple(config.work_ids),
                destination_ids=tuple(config.destination_ids),
                source_ids=tuple(config.source_ids),
                button_ids=tuple(config.button_ids),
                process_kind=config.process_kind,
                variant=config.variant,
                parking_id=config.get("parking_id"),
                visual_hz=config.get("visual_hz"),
                required_dwell_s=config.get("required_dwell_s"),
            )
        self._reset_process(self.configured_seed)

    def vessel_geometry(self, entity_id):
        # Reuse resolved declarations for immutable runtime configurations.
        if entity_id in self._declared_vessels:
            return self._declared_vessels[entity_id]
        return self.declared_parameters(entity_id).get("liquid_vessel", {})

    def declared_parameters(self, entity_id, *default):
        """Read resolved entity parameters when task configuration is immutable."""
        parameters = getattr(self, "_declared_parameters", {}).get(entity_id)
        if parameters is not None:
            return parameters
        return next(
            (e["parameters"] for e in self.config.entities if e["entity_id"] == entity_id),
            *default,
        )

    def _reset_process(self, seed):
        self.model = self.create_model(seed)
        self.since, self.visual_tick = None, -1
        self.armed = {name: True for name in self.config.button_ids}

    def build_scene(self, builder):
        for entity in self.definitions:
            builder.add(entity)

    def reset(self, context, rng):
        self._reset_process(getattr(self, "episode_seed", 0))
        dx, dy = self.config.pickup_jitter_m
        for name, e in context.entity_specs.items():
            if e.role == "movable":
                p = e.position
                context.set_initial_pose(
                    name, (p[0] + rng.uniform(-dx, dx), p[1] + rng.uniform(-dy, dy), p[2])
                )
            elif e.role == "mechanism":
                context.set_initial_pose(name, e.position)

    def sample_episode(self, seed):
        self.begin_episode(seed)
        self.definitions = configured_entities(self.task_id, self.config.entities)

    def sample(self, state, *, detect_presses=False):
        config = self._sample_config
        entities = state["entities"]
        items = []
        for i, name in enumerate(config.work_ids):
            target_id = config.destination_ids[i]
            obj, dest = entities[name], entities[target_id]
            p, center = obj["position"], dest["position"]
            contacts = obj.get("support_contact_n", {})
            target_contact = contacts.get(target_id, 0) > 0.01
            destination_contact = any(contacts.get(n, 0) > 0.01 for n in config.destination_ids)
            source_contact = any(contacts.get(n, 0) > 0.01 for n in config.source_ids)
            force = obj.get("contact_force_n") or {}
            speed = sqrt(sum(v * v for v in obj["velocity"]))
            delivered = (
                hypot(p[0] - center[0], p[1] - center[1]) < 0.035
                and p[2] < 0.875
                and speed < 0.06
                and target_contact
            )
            cover_removed = False
            items.append(
                dict(
                    p=p,
                    cover_removed=cover_removed,
                    source_contact=source_contact,
                    destination_contact=destination_contact,
                    press_contact=max(force.get("left_finger_n", 0), force.get("right_finger_n", 0))
                    > 0.1,
                    delivered=delivered,
                    heating_zone=abs(p[0] - 0.08) < 0.045
                    and abs(p[1] + 0.22) < 0.045
                    and p[2] < 0.85,
                )
            )
        sample = {"items": items, "presses": []}
        for i, name in enumerate(config.button_ids if detect_presses else ()):
            button = entities[name]
            q = button["displacement_m"]
            if q < 0.003:
                self.armed[name] = True
            force = button.get("contact_force_n") or {}
            if (
                q > 0.006
                and max(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) > 0.1
                and self.armed[name]
            ):
                sample["presses"].append(i)
                self.armed[name] = False
        if config.variant == 3:
            p, center = (
                entities["blocker"]["position"],
                entities[config.parking_id]["position"],
            )
            sample["cleared"] = hypot(p[0] - center[0], p[1] - center[1]) < 0.05 and p[2] < 0.88
        return sample

    def update(self, state, dt):
        return self._advance_from_sample(dt, self.sample(state, detect_presses=True))

    def _advance_from_sample(self, dt, sample, **advance_options):
        self.model.advance(dt, sample, **advance_options)
        tick = int(self.model.time * self._sample_config.visual_hz + 1e-8)
        if tick == self.visual_tick:
            return ()
        self.visual_tick = tick
        return self.visual_commands()

    def visual_commands(self):
        raise NotImplementedError

    def _completion_sample(self, state):
        return self.sample(state)

    def evaluate(self, state):
        sample = self._completion_sample(state)
        config = self._sample_config
        ready = self.model.ready(sample) and (config.variant != 3 or sample["cleared"])
        if self.model.failure:
            return TaskResult(TaskStatus.FAILURE, self.model.failure)
        if not ready:
            self.since = None
        elif self.since is None:
            self.since = state["sim_time_s"]
        if (
            self.since is not None
            and state["sim_time_s"] - self.since >= config.required_dwell_s - 1e-8
        ):
            return TaskResult(TaskStatus.SUCCESS, "process_complete")
        return TaskResult(TaskStatus.RUNNING, metrics={"process_time_s": self.model.time})

    def state_fields(self):
        return {"process": self.model.observe()}
