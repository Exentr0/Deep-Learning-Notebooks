import gym
import numpy as np
import pygame
import pymunk
import pymunk.pygame_util
import shapely.geometry as sg
import cv2
from pymunk.vec2d import Vec2d

WINDOW_SIZE_PIXELS = 512
SIMULATION_HZ = 100
PD_CONTROLLER_K_P = 100
PD_CONTROLLER_K_V = 20
AGENT_RADIUS_PIXELS = 15
TEE_SCALE_PIXELS = 30
SUCCESS_COVERAGE_THRESHOLD = 0.9
WALL_THICKNESS = 2


def convert_pymunk_body_to_shapely_geometry(body, shapes):
    geometry_list = []
    for shape in shapes:
        if isinstance(shape, pymunk.shapes.Poly):
            vertices = [body.local_to_world(v) for v in shape.get_vertices()]
            vertices += [vertices[0]]
            geometry_list.append(sg.Polygon(vertices))
        else:
            raise RuntimeError(f'Unsupported shape type {type(shape)}')
    return sg.MultiPolygon(geometry_list)


def convert_6d_to_5d(state_6d):
    state_6d = np.asarray(state_6d)
    if state_6d.shape[-1] != 6:
        if state_6d.shape[-1] == 5:
            return state_6d
        raise ValueError(f"Expected 6D state, got shape {state_6d.shape}")

    if state_6d.ndim == 1:
        x, y, block_x, block_y, sin_a, cos_a = state_6d
    else:
        x = state_6d[..., 0]
        y = state_6d[..., 1]
        block_x = state_6d[..., 2]
        block_y = state_6d[..., 3]
        sin_a = state_6d[..., 4]
        cos_a = state_6d[..., 5]

    angle = np.mod(np.arctan2(sin_a, cos_a), 2 * np.pi)

    if state_6d.ndim == 1:
        return np.array([x, y, block_x, block_y, angle], dtype=np.float64)
    else:
        return np.stack([x, y, block_x, block_y, angle], axis=-1)


def convert_5d_to_6d(state_5d):
    state_5d = np.asarray(state_5d)
    if state_5d.shape[-1] != 5:
        if state_5d.shape[-1] == 6:
            return state_5d
        raise ValueError(f"Expected 5D state, got shape {state_5d.shape}")

    if state_5d.ndim == 1:
        x, y, block_x, block_y, angle = state_5d
    else:
        x = state_5d[..., 0]
        y = state_5d[..., 1]
        block_x = state_5d[..., 2]
        block_y = state_5d[..., 3]
        angle = state_5d[..., 4]

    sin_a = np.sin(angle)
    cos_a = np.cos(angle)

    if state_5d.ndim == 1:
        return np.array([x, y, block_x, block_y, sin_a, cos_a], dtype=np.float64)
    else:
        return np.stack([x, y, block_x, block_y, sin_a, cos_a], axis=-1)


class PushTEnv(gym.Env):
    metadata = {"render.modes": ["human", "rgb_array"], "video.frames_per_second": 10}
    reward_range = (0., 1.)

    def __init__(
            self,
            legacy=False,
            block_cog=None,
            damping=None,
            render_action=False,
            render_size=96,
            reset_to_state=None
    ):
        self._seed = None
        self.seed()
        self.window_size = WINDOW_SIZE_PIXELS
        self.render_size = render_size
        self.sim_hz = SIMULATION_HZ
        self.k_p = PD_CONTROLLER_K_P
        self.k_v = PD_CONTROLLER_K_V
        self.control_hz = self.metadata['video.frames_per_second']
        self.legacy = legacy

        # Use 6D state: [x, y, block_x, block_y, sin(angle), cos(angle)]
        self.observation_space = gym.spaces.Box(
            low=np.array([0, 0, 0, 0, -1.0, -1.0], dtype=np.float64),
            high=np.array([self.window_size, self.window_size,
                          self.window_size, self.window_size, 1.0, 1.0], dtype=np.float64),
            shape=(6,),
            dtype=np.float64
        )

        self.action_space = gym.spaces.Box(
            low=np.array([0, 0], dtype=np.float64),
            high=np.array([self.window_size, self.window_size], dtype=np.float64),
            shape=(2,),
            dtype=np.float64
        )

        self.block_cog = block_cog
        self.damping = damping
        self.render_action = render_action

        self.window = None
        self.clock = None
        self.screen = None
        self.space = None
        self.teleop = None
        self.render_buffer = None
        self.latest_action = None
        self.reset_to_state = reset_to_state

    def reset(self):
        seed = self._seed
        self._setup_physics_simulation()

        if self.block_cog is not None:
            self.block.center_of_gravity = self.block_cog
        if self.damping is not None:
            self.space.damping = self.damping

        state = self.reset_to_state
        if state is None:
            rng = np.random.default_rng()  # fresh RNG each reset()
            angle = rng.uniform(-np.pi, np.pi)

            state = np.array([
                rng.integers(50, 450),
                rng.integers(50, 450),
                rng.integers(100, 400),
                rng.integers(100, 400),
                np.sin(angle),
                np.cos(angle)
            ], dtype=np.float64)

        self._set_state(state)
        return self._get_observation()

    def step(self, action):
        dt = 1.0 / self.sim_hz
        self.n_contact_points = 0
        n_simulation_steps = self.sim_hz // self.control_hz

        if action is not None:
            self.latest_action = action
            for i in range(n_simulation_steps):
                acceleration = (
                        self.k_p * (action - self.agent.position) +
                        self.k_v * (Vec2d(0, 0) - self.agent.velocity)
                )
                self.agent.velocity += acceleration * dt
                self.space.step(dt)

        goal_body = self._create_goal_pose_body(self.goal_pose)
        goal_geometry = convert_pymunk_body_to_shapely_geometry(goal_body, self.block.shapes)
        block_geometry = convert_pymunk_body_to_shapely_geometry(self.block, self.block.shapes)

        intersection_area = goal_geometry.intersection(block_geometry).area
        goal_area = goal_geometry.area
        coverage = intersection_area / goal_area
        reward = np.clip(coverage / SUCCESS_COVERAGE_THRESHOLD, 0, 1)
        episode_done = coverage > SUCCESS_COVERAGE_THRESHOLD

        observation = self._get_observation()
        info = self._get_info()

        return observation, reward, episode_done, info

    def render(self, mode):
        return self._render_frame(mode)

    def _get_observation(self):
        internal_state = np.array(
            tuple(self.agent.position) +
            tuple(self.block.position) +
            (self.block.angle % (2 * np.pi),)
        )
        return convert_5d_to_6d(internal_state)

    def _create_goal_pose_body(self, pose):
        mass = 1
        inertia = pymunk.moment_for_box(mass, (50, 100))
        body = pymunk.Body(mass, inertia)
        body.position = pose[:2].tolist()
        body.angle = pose[2]
        return body

    def _get_info(self):
        n_simulation_steps = self.sim_hz // self.control_hz
        n_contact_points_per_step = int(np.ceil(self.n_contact_points / n_simulation_steps))

        return {
            'pos_agent': np.array(self.agent.position),
            'vel_agent': np.array(self.agent.velocity),
            'block_pose': np.array(list(self.block.position) + [self.block.angle]),
            'goal_pose': self.goal_pose,
            'n_contacts': n_contact_points_per_step
        }

    def _render_frame(self, mode):
        if self.window is None and mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        if self.clock is None and mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((255, 255, 255))
        self.screen = canvas

        draw_options = pymunk.pygame_util.DrawOptions(canvas)

        goal_body = self._create_goal_pose_body(self.goal_pose)
        for shape in self.block.shapes:
            goal_points = [
                pymunk.pygame_util.to_pygame(goal_body.local_to_world(v), draw_options.surface)
                for v in shape.get_vertices()
            ]
            goal_points += [goal_points[0]]
            pygame.draw.polygon(canvas, self.goal_color, goal_points)

        self.space.debug_draw(draw_options)

        if mode == "human":
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()

        img = np.transpose(
            np.array(pygame.surfarray.pixels3d(canvas)),
            axes=(1, 0, 2)
        )
        img = cv2.resize(img, (self.render_size, self.render_size))

        if self.render_action and (self.latest_action is not None):
            action = np.array(self.latest_action)
            coord = (action / 512 * 96).astype(np.int32)
            marker_size = int(8 / 96 * self.render_size)
            thickness = int(1 / 96 * self.render_size)
            cv2.drawMarker(
                img, coord,
                color=(255, 0, 0),
                markerType=cv2.MARKER_CROSS,
                markerSize=marker_size,
                thickness=thickness
            )

        return img

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()

    def seed(self, seed=None):
        if seed is None:
            seed = np.random.randint(0, 25536)
        self._seed = seed
        self.np_random = np.random.default_rng(seed)

    def _handle_collision(self, arbiter, space, data):
        self.n_contact_points += len(arbiter.contact_point_set.points)

    def _set_state(self, state):
        if isinstance(state, np.ndarray):
            state = state.tolist()

        if len(state) == 6:
            state_5d = convert_6d_to_5d(np.array(state, dtype=np.float64))
            state = state_5d.tolist()

        agent_position = state[:2]
        block_position = state[2:4]
        block_rotation = state[4]

        self.agent.position = agent_position

        if self.legacy:
            self.block.position = block_position
            self.block.angle = block_rotation
        else:
            self.block.angle = block_rotation
            self.block.position = block_position

        self.space.step(1.0 / self.sim_hz)

    def _setup_physics_simulation(self):
        self.space = pymunk.Space()
        self.space.gravity = 0, 0
        self.space.damping = 0
        self.teleop = False
        self.render_buffer = list()

        walls = [
            self._create_wall_segment((5, 506), (5, 5)),
            self._create_wall_segment((5, 5), (506, 5)),
            self._create_wall_segment((506, 5), (506, 506)),
            self._create_wall_segment((5, 506), (506, 506))
        ]
        self.space.add(*walls)

        self.agent = self._create_circle_body((256, 400), AGENT_RADIUS_PIXELS)
        self.block = self._create_tee_body((256, 300), 0)
        self.goal_color = pygame.Color('LightGreen')
        self.goal_pose = np.array([256, 256, np.pi / 4])

        self.collision_handeler = self.space.add_collision_handler(0, 0)
        self.collision_handeler.post_solve = self._handle_collision
        self.n_contact_points = 0

    def _create_wall_segment(self, point_a, point_b):
        shape = pymunk.Segment(self.space.static_body, point_a, point_b, WALL_THICKNESS)
        shape.color = pygame.Color('LightGray')
        return shape

    def _create_circle_body(self, position, radius):
        body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        body.position = position
        body.friction = 1
        shape = pymunk.Circle(body, radius)
        shape.color = pygame.Color('RoyalBlue')
        self.space.add(body, shape)
        return body

    def _create_tee_body(
            self,
            position,
            angle,
            scale=TEE_SCALE_PIXELS,
            color='LightSlateGray',
            mask=pymunk.ShapeFilter.ALL_MASKS()
    ):
        mass = 1
        length = 4

        horizontal_bar_vertices = [
            (-length * scale / 2, scale),
            (length * scale / 2, scale),
            (length * scale / 2, 0),
            (-length * scale / 2, 0)
        ]
        vertical_bar_vertices = [
            (-scale / 2, scale),
            (-scale / 2, length * scale),
            (scale / 2, length * scale),
            (scale / 2, scale)
        ]

        inertia_horizontal = pymunk.moment_for_poly(mass, vertices=horizontal_bar_vertices)
        inertia_vertical = pymunk.moment_for_poly(mass, vertices=horizontal_bar_vertices)
        body = pymunk.Body(mass, inertia_horizontal + inertia_vertical)

        shape_horizontal = pymunk.Poly(body, horizontal_bar_vertices)
        shape_vertical = pymunk.Poly(body, vertical_bar_vertices)

        shape_horizontal.color = pygame.Color(color)
        shape_vertical.color = pygame.Color(color)
        shape_horizontal.filter = pymunk.ShapeFilter(mask=mask)
        shape_vertical.filter = pymunk.ShapeFilter(mask=mask)

        body.center_of_gravity = (
                                         shape_horizontal.center_of_gravity + shape_vertical.center_of_gravity
                                 ) / 2
        body.position = position
        body.angle = angle
        body.friction = 1

        self.space.add(body, shape_horizontal, shape_vertical)
        return body