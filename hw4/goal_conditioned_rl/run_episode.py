"""Run the Q-network on the environment for fixed steps.

Complete the code marked TODO."""
import numpy as np # pylint: disable=unused-import
import torch # pylint: disable=unused-import


def run_episode(
    env,
    q_net, # pylint: disable=unused-argument
    steps_per_episode,
):
    """Runs the current policy on the given environment.

    Args:
        env (gym): environment to generate the state transition
        q_net (QNetwork): Q-Network used for computing the next action
        steps_per_episode (int): number of steps to run the policy for

    Returns:
        episode_experience (list): list containing the transitions
                        (state, action, reward, next_state, goal_state)
        episodic_return (float): reward collected during the episode
        succeeded (bool): DQN succeeded to reach the goal state or not
    """

    # list for recording what happened in the episode
    episode_experience = []
    succeeded = False
    episodic_return = 0.0

    # reset the environment to get the initial state
    state, goal_state = env.reset() # pylint: disable=unused-variable

    for _ in range(steps_per_episode):

        # ======================== TODO modify code ========================
        # append goal state to input, and prepare for feeding to the q-network
        state = np.asarray(state, dtype=np.float32)
        goal_state = np.asarray(goal_state, dtype=np.float32)
        state_goal = np.concatenate([state, goal_state]).astype(np.float32)

        # forward pass to find action (greedy with respect to Q-network)
        with torch.no_grad():
            q_input = torch.from_numpy(state_goal).unsqueeze(0)
            q_values = q_net(q_input)
            action = int(torch.argmax(q_values, dim=-1).item())

        # take action, use env.step
        next_state, reward_this_step, done, info = env.step(action)
        next_state = np.asarray(next_state, dtype=np.float32)
        reward_val = float(reward_this_step)

        # add transition to episode_experience as a tuple of
        # (state, action, reward, next_state, goal)
        episode_experience.append(
            (state.copy(), action, np.float32(reward_val), next_state.copy(), goal_state.copy())
        )

        # update episodic return
        episodic_return += reward_val

        # update state
        state = next_state

        # update succeeded bool from the info returned by env.step
        if info.get("successful_this_state", False):
            succeeded = True

        # break the episode if done=True
        if done:
            break
        # ========================      END TODO       ========================

    return episode_experience, episodic_return, succeeded
