"""Task-specific privileged recovery continuations for the RoboTwin-MeM hard 8."""

from __future__ import annotations


class RecoveryNotPossible(RuntimeError):
    pass


def _assert_recoverable(env):
    if not getattr(env, "plan_success", True):
        raise RecoveryNotPossible("simulator motion planner is already in a failed state")
    if getattr(env, "fail_flag", False):
        raise RecoveryNotPossible("task state machine has latched an irreversible failure")


def _cover_blocks_hard(env):
    _assert_recoverable(env)
    if env.phase == "inspect":
        for slot in range(int(env.inspect_pointer), env.num_slots):
            env.inspect_cover(slot)
            _assert_recoverable(env)
    if env.phase == "final":
        for order in range(int(env.final_pointer), env.num_slots):
            env.final_open_cover(env.color_order_slots[order])
            _assert_recoverable(env)


def _pick_the_unhidden_block(env):
    _assert_recoverable(env)
    if env.phase == "inspect":
        for slot in range(int(env.inspect_pointer), env.num_reference_slots):
            env.inspect_cover(slot)
            _assert_recoverable(env)
    if env.phase == "pickup" and not env.pickup_done:
        env.pick_target_block()
    _assert_recoverable(env)


def _find_seal_and_seal_stamp(env):
    _assert_recoverable(env)
    seal_idx = int(env.seal_in_cover.index(1))
    if not env.seal_in_stamp_once:
        # The first-seal cover is the final inspection event needed. If the
        # seal is already on the table, skip the inspection and finish the task.
        seal_pose = env.seal.get_pose().p
        stamp_pose = env.target.get_pose().p
        already_stamped = bool(
            abs(seal_pose[0] - stamp_pose[0]) < 0.01
            and abs(seal_pose[1] - stamp_pose[1]) < 0.01
            and seal_pose[2] < 0.84
        )
        if not already_stamped:
            cover_pose = env.covers[seal_idx].get_pose().p
            x, y = float(cover_pose[0]), float(cover_pose[1])
            arm_tag = "left" if x < 0 else "right"
            name = ["left", "middle_left", "middle_right", "right"][seal_idx]
            target_pose = [x, y + 0.13, 0.741]
            language = f"Take out the seal in the {name} cover."
            env.move(env.grasp_actor(env.covers[seal_idx], arm_tag=arm_tag, pre_grasp_dis=0.05), language_annotation=language)
            env.move(env.move_by_displacement(arm_tag=arm_tag, z=0.08), language_annotation=language)
            env.move(env.move_by_displacement(arm_tag=arm_tag, y=0.11), language_annotation=language)
            env.move(env.place_actor(env.covers[seal_idx], target_pose=target_pose + env.quat_of_target_pose, arm_tag=arm_tag, functional_point_id=0, pre_dis=0.05, dis=0.005), language_annotation=language)
            env.move(env.move_by_displacement(arm_tag=arm_tag, z=0.1), language_annotation=language)
            env.move(env.grasp_actor(env.seal, arm_tag=arm_tag, pre_grasp_dis=0.05), language_annotation=language)
            env.move(env.move_by_displacement(arm_tag=arm_tag, z=0.08), language_annotation=language)
            env.move(env.place_actor(env.seal, target_pose=[x, y - 0.15, 0.741] + [1, 0, 0, 0], arm_tag=arm_tag, pre_dis=0.05, dis=0.005), language_annotation=language)
            env.move(env.move_by_displacement(arm_tag=arm_tag, z=0.1), language_annotation=language)
            env.idx = seal_idx
            env.seal_in_stamp_once = True
        else:
            arm_tag = "left" if env.covers[seal_idx].get_pose().p[0] < 0 else "right"
            x, y = env.covers[seal_idx].get_pose().p[:2]
            target_pose = [float(x), float(y + 0.13), 0.741]
            env.idx = seal_idx
    else:
        arm_tag = "left" if env.covers[seal_idx].get_pose().p[0] < 0 else "right"
        x, y = env.covers[seal_idx].get_pose().p[:2]
        target_pose = [float(x), float(y + 0.13), 0.741]

    # Complete the same stamp and restoration sequence as the task expert.
    language = "Pick up the seal and stamp it."
    env.move(env.grasp_actor(env.seal, arm_tag=arm_tag, pre_grasp_dis=0.05), language_annotation=language)
    env.move(env.move_by_displacement(arm_tag=arm_tag, z=0.1), language_annotation=language)
    env.move(env.place_actor(env.seal, target_pose=env.target_pose, arm_tag=arm_tag, pre_dis=0.05, dis=0.005), language_annotation=language)
    env.seal_in_stamp_once = True
    env.move(env.move_by_displacement(arm_tag=arm_tag, z=0.1), language_annotation="Put the seal back into the original lid.")
    env.move(env.grasp_actor(env.covers[seal_idx], arm_tag=arm_tag, pre_grasp_dis=0.05), language_annotation="Put the seal back into the original lid.")
    env.move(env.move_by_displacement(arm_tag=arm_tag, z=0.08), language_annotation="Put the seal back into the original lid.")
    env.move(env.place_actor(env.covers[seal_idx], target_pose=target_pose + env.quat_of_target_pose, arm_tag=arm_tag, functional_point_id=0, pre_dis=0.05, dis=0.005), language_annotation="Put the seal back into the original lid.")
    env.move(env.move_by_displacement(arm_tag=arm_tag, z=0.05), language_annotation="Put the seal back into the original lid.")
    env.move(env.back_to_origin(arm_tag=arm_tag))
    env.move(env.grasp_actor(env.seal, arm_tag=arm_tag, pre_grasp_dis=0.05), language_annotation="Put the seal back into the original lid.")
    env.move(env.move_by_displacement(arm_tag=arm_tag, z=0.18), language_annotation="Put the seal back into the original lid.")
    env.move(env.place_actor(env.seal, target_pose=[float(x), float(y), 0.741] + [1, 0, 0, 0], arm_tag=arm_tag, pre_dis=0.05, dis=0.005), language_annotation="Put the seal back into the original lid.")
    env.move(env.move_by_displacement(arm_tag=arm_tag, z=0.18), language_annotation="Put the seal back into the original lid.")
    env.move(env.grasp_actor(env.covers[seal_idx], arm_tag=arm_tag, pre_grasp_dis=0.05), language_annotation="Put the seal back into the original lid.")
    env.move(env.move_by_displacement(arm_tag=arm_tag, z=0.1), language_annotation="Put the seal back into the original lid.")
    env.move(env.place_actor(env.covers[seal_idx], target_pose=[float(x), float(y), 0.741] + env.quat_of_target_pose, arm_tag=arm_tag, functional_point_id=0, pre_dis=0.05, dis=0.005), language_annotation="Put the seal back into the original lid.")


def _pick_objects_in_order(env):
    _assert_recoverable(env)
    env._update_history_flags()
    if env.stage_id == 0:
        for index in range(env.cover_num):
            if not env.cover_opened_once[index]:
                env.open_cover_and_put_back(index)
                _assert_recoverable(env)
    for order_index in range(int(env.pick_progress), env.cover_num):
        if env.stage_id < 2:
            env.pick_front_object_in_memory_order(order_index)
            _assert_recoverable(env)


def _press_button_keyframe(env):
    _assert_recoverable(env)
    if env.press_cnt_1 > env.card_id_1 or env.press_cnt_2 > env.card_id_2 or env.press_cnt_check_button > 1:
        raise RecoveryNotPossible("button was pressed too many times to satisfy the task")
    if env.press_cnt_1 < env.card_id_1:
        env.press_button_sequence(env.button1, "left", env.card_id_1 - env.press_cnt_1, "Press the left button the required number of times.", "press_flag_1", "press_cnt_1", save_keyframe=True)
    if env.press_cnt_2 < env.card_id_2:
        env.press_button_sequence(env.button2, "left", env.card_id_2 - env.press_cnt_2, "Press the middle button the required number of times.", "press_flag_2", "press_cnt_2", save_keyframe=True)
    if env.press_cnt_check_button < 1:
        env.move(env.back_to_origin(arm_tag="left"), language_annotation="Press the confirm button once.")
        env.press_button_once(env.check_button, "right", "Press the confirm button once.", "press_flag_check_button", "press_cnt_check_button", press_depth=-0.045)
        env.move(env.back_to_origin(arm_tag="right"), language_annotation="Press the confirm button once.")
        env.set_button_unpressed(env.check_button)
        env.update_button_reset(env.check_button, "press_flag_check_button")


def _rearrange_blocks_hard(env):
    _assert_recoverable(env)
    first = int(env.demo_first_block_id)
    other = int(env.demo_other_block_id)
    first_name = env.block_names[first]
    if env.phase == "move_first_to_center":
        env.move_block_to_center(first, f"Move the {first_name} block to the center.")
    if env.phase == "wait_first_press":
        env.press_button("Press the button after moving the first block to center.")
    if env.phase == "restore_layout":
        env.move_block_back_home(first, "Return the first block to its home mat.")
    if env.phase == "wait_second_press":
        env.press_button("Press the button after restoring the first block.")
    if env.phase == "move_other_to_center":
        env.move_block_to_center(other, f"Move the other {env.block_names[other]} block to the center.")
    if env.phase == "wait_third_press":
        env.press_button("Press the button after moving the second block to center.")


def _put_back_block_hard(env):
    _assert_recoverable(env)
    sides = list(env.demo_first_visit_side_ids)
    # Prefer the side actually visited in this rollout; if no visit was
    # completed yet, use the task's seeded expert side assignment.
    sides = [actual if actual is not None else int(sides[row]) for row, actual in enumerate(env.actual_first_visit_side_ids)]
    labels = ["left", "right"]
    for row in range(2):
        if env.actual_first_visit_side_ids[row] is None:
            env.move_block_to_outer_pad(row, sides[row], f"Move the {env.block_names[row]} block to the {labels[sides[row]]} outer pad.")
        center_return_done = (
            env.first_center_return_achieved if row == 0 else env.second_center_return_achieved
        )
        if not center_return_done:
            env.move_block_to_center(row, "Return the block to the center position in its row.")
        if env.press_cnt < row + 1:
            env.press_button("Press the button after finishing the row sequence.")
    for row in range(2):
        if not env._block_on_outer_pad(row, sides[row]):
            env.move_block_to_outer_pad(row, sides[row], "Restore the block to the same outer pad it first visited.")
    if env.press_cnt < 3:
        env.press_button("Press the button after both blocks are restored to their first-visited pads.")


def _reproduce_route(env):
    _assert_recoverable(env)

    def place(block, pose, language):
        env.move(env.grasp_actor(block, arm_tag="right", pre_grasp_dis=0.08, grasp_dis=0.02), language_annotation=language)
        env.move(env.move_by_displacement(arm_tag="right", z=0.1), language_annotation=language)
        env.move(env.place_actor(block, target_pose=pose, functional_point_id=2, dis=0.01), language_annotation=language)

    if env.stage_id == 0:
        for route_index in range(len(env.actual_route_ids), len(env.route_ids)):
            mat_id = env.route_ids[route_index]
            place(env.block1, env.route_poses[route_index], f"Move red block 1 to the {env.mat_names[mat_id]} mat.")
            env.update_task_state()
            _assert_recoverable(env)
    if env.stage_id == 1:
        place(env.block1, env.center_pose, "Move red block 1 back to center.")
        env.update_task_state()
        env.press_button()
        env.update_task_state()
    if env.stage_id == 2:
        for route_index in range(int(env.block2_route_progress), len(env.route_ids)):
            mat_id = env.route_ids[route_index]
            place(env.block2, env.route_poses[route_index], f"Move red block 2 to the {env.mat_names[mat_id]} mat.")
            env.update_task_state()
            _assert_recoverable(env)
    if env.stage_id == 3:
        env.press_button()
        env.update_task_state()


RECOVERY_SOLVERS = {
    "cover_blocks_hard": _cover_blocks_hard,
    "pick_the_unhidden_block": _pick_the_unhidden_block,
    "find_seal_and_seal_stamp": _find_seal_and_seal_stamp,
    "pick_objects_in_order": _pick_objects_in_order,
    "put_back_block_hard": _put_back_block_hard,
    "press_button_keyframe": _press_button_keyframe,
    "rearrange_blocks_hard": _rearrange_blocks_hard,
    "reproduce_route": _reproduce_route,
}


def recover(env, task: str) -> bool:
    try:
        solver = RECOVERY_SOLVERS[task]
    except KeyError as error:
        raise RecoveryNotPossible(f"No privileged recovery solver for task {task}") from error
    _assert_recoverable(env)
    solver(env)
    return bool(env.check_success())
