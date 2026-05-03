import numpy as np
class SensorSuite:
    def __init__(self, seed=13):
        self.rng = np.random.default_rng(seed)
        self.sensor_specs = {"radar":{"R":np.diag([2.0,4.0]),"base_p":0.90},"eo":{"R":np.diag([5.0,1.5]),"base_p":0.75},"ir":{"R":np.diag([4.0,4.0]),"base_p":0.70},"rf":{"R":np.diag([12.0,12.0]),"base_p":0.55}}
        self._dropout_frames = {k: 0 for k in self.sensor_specs}

    def detect(self, true_state, t, action=None, dropout_prob=0.0, false_det_rate=0.0, world_size=100):
        true_pos = true_state[:2]
        detections = []

        for name, spec in self.sensor_specs.items():
            p = spec['base_p']
            if 35 <= t <= 65:
                if name in ['eo','ir']: p *= 0.05
                if name == 'radar':    p *= 0.30
                if name == 'rf':       p *= 0.20
            if action:
                if 'radar' in action and name == 'radar': p = min(0.98, p+0.30)
                if 'eo'    in action and name == 'eo':    p = min(0.95, p+0.30)
                if 'ir'    in action and name == 'ir':    p = min(0.92, p+0.30)
                if 'rf'    in action and name == 'rf':    p = min(0.90, p+0.30)
                if action == 'multi_sensor_confirm':      p = min(0.96, p+0.18)

            # Sensor dropout: each frame a sensor may black out for 3-8 frames
            if self._dropout_frames[name] > 0:
                self._dropout_frames[name] -= 1
                # sensor is dead this frame — no detection
            else:
                if dropout_prob > 0 and self.rng.random() < dropout_prob:
                    self._dropout_frames[name] = int(self.rng.integers(3, 9))
                else:
                    if self.rng.random() < p:
                        detections.append({'sensor': name, 'z': self.rng.multivariate_normal(true_pos, spec['R']), 'R': spec['R'], 'p_detect': p, 'is_false': False})

        # False detections: Poisson-distributed random returns anywhere in the world
        if false_det_rate > 0:
            n_false = int(self.rng.poisson(false_det_rate))
            sensor_names = list(self.sensor_specs.keys())
            for _ in range(n_false):
                name = sensor_names[int(self.rng.integers(0, len(sensor_names)))]
                false_pos = self.rng.uniform(5, world_size - 5, size=2)
                detections.append({'sensor': name, 'z': self.rng.multivariate_normal(false_pos, self.sensor_specs[name]['R']), 'R': self.sensor_specs[name]['R'], 'p_detect': 0.0, 'is_false': True})

        return detections

    @property
    def dropped_sensors(self):
        """Return set of sensor names currently blacked out."""
        return {k for k, v in self._dropout_frames.items() if v > 0}
