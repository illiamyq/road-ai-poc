import gymnasium as gym


class IsSuccess(gym.Wrapper):
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            info["is_success"] = bool(info.get("success") and not info.get("crashed"))
        return obs, reward, terminated, truncated, info