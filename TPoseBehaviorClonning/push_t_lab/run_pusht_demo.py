#!/usr/bin/env python3

from dataclasses import dataclass
from typing import Tuple, Optional

import numpy as np
import pygame
import cv2
from push_t_lab.pusht_envi.pusht_env import PushTEnv


DEFAULT_RENDER_SIZE_PIXELS = 96
ENVIRONMENT_WINDOW_SIZE_PIXELS = 512
OBSERVATION_WINDOW_SIZE_PIXELS = 256
PYGAME_RENDER_DELAY_MS = 10
INTERACTIVE_MODE_FPS = 10


class ObservationWindow:
    def __init__(self, window_size: int = OBSERVATION_WINDOW_SIZE_PIXELS):
        self.window_size = window_size
        self.window_name = "96x96 Observation (Neural Network Input)"
        self.initialized = False

    def initialize(self) -> None:
        if not self.initialized:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, self.window_size, self.window_size)
            self.initialized = True

    def display_observation(self, observation_image: np.ndarray) -> None:
        if not self.initialized:
            self.initialize()

        observation_bgr = cv2.cvtColor(observation_image, cv2.COLOR_RGB2BGR)
        scaled_observation = cv2.resize(
            observation_bgr,
            (self.window_size, self.window_size),
            interpolation=cv2.INTER_NEAREST
        )

        cv2.imshow(self.window_name, scaled_observation)
        cv2.waitKey(1)

    def close(self) -> None:
        if self.initialized:
            cv2.destroyWindow(self.window_name)
            self.initialized = False


@dataclass
class EpisodeResult:
    total_steps: int
    cumulative_reward: float
    task_completed: bool

    def __str__(self) -> str:
        return (
            f"Steps: {self.total_steps}, "
            f"Total reward: {self.cumulative_reward:.4f}, "
            f"Success: {self.task_completed}"
        )


def create_pusht_environment(
    render_size: int = DEFAULT_RENDER_SIZE_PIXELS,
    show_action_visualization: bool = False
) -> PushTEnv:
    return PushTEnv(
        render_size=render_size,
        render_action=show_action_visualization
    )


def user_pressed_quit(pygame_events: list) -> bool:
    for event in pygame_events:
        if event.type == pygame.QUIT:
            return True
        if event.type == pygame.KEYDOWN and event.key == pygame.K_q:
            return True
    return False


def user_pressed_reset(pygame_events: list) -> bool:
    for event in pygame_events:
        if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
            return True
    return False


def run_single_episode_with_random_actions(
    environment: PushTEnv,
    max_steps: int,
    enable_rendering: bool,
    observation_window: Optional[ObservationWindow] = None
) -> Optional[EpisodeResult]:
    observation = environment.reset()
    episode_finished = False
    current_step = 0
    cumulative_reward = 0.0

    while not episode_finished and current_step < max_steps:
        target_position = environment.action_space.sample()
        observation, reward, episode_finished, info = environment.step(target_position)
        cumulative_reward += reward

        if enable_rendering:
            observation_image = environment.render(mode='human')

            if observation_window is not None:
                observation_window.display_observation(observation_image)

            pygame.time.wait(PYGAME_RENDER_DELAY_MS)

        current_step += 1

        if user_pressed_quit(pygame.event.get()):
            environment.close()
            if observation_window is not None:
                observation_window.close()
            return None

    return EpisodeResult(
        total_steps=current_step,
        cumulative_reward=cumulative_reward,
        task_completed=episode_finished
    )


def run_random_policy_demonstration(
    enable_rendering: bool = True,
    num_episodes: int = 3,
    max_steps_per_episode: int = 200,
    show_observation_window: bool = True
) -> None:
    print("Creating Push-T environment...")
    environment = create_pusht_environment(show_action_visualization=False)

    print(f"Observation space: {environment.observation_space}")
    print(f"Action space: {environment.action_space}")
    print()

    observation_window = ObservationWindow() if show_observation_window else None

    for episode_number in range(1, num_episodes + 1):
        print(f"Episode {episode_number}/{num_episodes}")

        result = run_single_episode_with_random_actions(
            environment=environment,
            max_steps=max_steps_per_episode,
            enable_rendering=enable_rendering,
            observation_window=observation_window
        )

        if result is None:
            print("User quit early")
            break

        print(f"  {result}")
        print()

    environment.close()
    if observation_window is not None:
        observation_window.close()
    print("Demo completed!")


@dataclass
class InteractiveSessionState:
    episode_finished: bool = False
    current_step_count: int = 0
    latest_observation: Optional[np.ndarray] = None


def convert_mouse_position_to_environment_action(
    mouse_screen_position: Tuple[int, int],
    action_space_low: np.ndarray,
    action_space_high: np.ndarray
) -> np.ndarray:
    action_from_mouse = np.array(mouse_screen_position, dtype=np.float64)
    clipped_action = np.clip(action_from_mouse, action_space_low, action_space_high)
    return clipped_action


def print_interactive_mode_instructions() -> None:
    print("Creating Push-T environment in interactive mode...")
    print()
    print("Controls:")
    print("  - Move mouse to control the agent (blue circle)")
    print("  - The agent follows your mouse cursor")
    print("  - Try to push the T-block into the green target area")
    print("  - Press 'Q' to quit")
    print("  - Press 'R' to reset the episode")
    print()


def run_interactive_control_session(show_observation_window: bool = True) -> None:
    print_interactive_mode_instructions()

    environment = create_pusht_environment(show_action_visualization=False)
    session_state = InteractiveSessionState()
    session_state.latest_observation = environment.reset()

    observation_window = ObservationWindow() if show_observation_window else None

    environment.render(mode='human')
    frame_rate_clock = pygame.time.Clock()

    while True:
        pygame_events = pygame.event.get()

        if user_pressed_quit(pygame_events):
            environment.close()
            if observation_window is not None:
                observation_window.close()
            return

        if user_pressed_reset(pygame_events):
            session_state.latest_observation = environment.reset()
            session_state.episode_finished = False
            session_state.current_step_count = 0
            print("Environment reset - new episode started")

        if not session_state.episode_finished:
            mouse_position = pygame.mouse.get_pos()

            action = convert_mouse_position_to_environment_action(
                mouse_screen_position=mouse_position,
                action_space_low=environment.action_space.low,
                action_space_high=environment.action_space.high
            )

            observation, reward, done, info = environment.step(action)
            session_state.latest_observation = observation
            session_state.episode_finished = done
            session_state.current_step_count += 1

            if done:
                print(
                    f"Episode completed! "
                    f"Steps: {session_state.current_step_count}, "
                    f"Final reward: {reward:.4f}"
                )

        observation_image = environment.render(mode='human')

        if observation_window is not None:
            observation_window.display_observation(observation_image)

        frame_rate_clock.tick(INTERACTIVE_MODE_FPS)


def main() -> None:
    import sys

    user_wants_interactive_mode = (
        len(sys.argv) > 1 and sys.argv[1] == "interactive"
    )

    if 1:
        run_interactive_control_session()
    else:
        run_random_policy_demonstration(
            enable_rendering=True,
            num_episodes=3,
            max_steps_per_episode=200
        )


if __name__ == "__main__":
    main()
