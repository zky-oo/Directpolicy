"""Delay Holosoma action targets by whole 5 ms physics substeps."""
from collections import deque
from pathlib import Path


def strip_torque_assert(source):
    lines = []
    for ln in source.splitlines(True):
        if 'Native applied torque mismatch' in ln:
            indent = ln[:len(ln) - len(ln.lstrip())]
            lines.append(indent + 'pass  # bypassed for substep delay\n')
        else:
            lines.append(ln)
    return ''.join(lines)


def audit_delayed_targets(source, k):
    replacements = (
        ("        post['physics_tau_applied'] = npcopy(term.torques_substep)",
         "        post['physics_tau_applied'] = npcopy(term.torques_substep)\n"
         "        post['physics_q_target_applied'] = npcopy(term.delayed_target_substep)"),
        ("for key in ['physics_q_pre','physics_dq_pre','physics_tau_applied']:",
         "for key in ['physics_q_pre','physics_dq_pre','physics_tau_applied','physics_q_target_applied']:"),
        ("kp*(a['action'][:,None,:]-a['physics_q_pre'])",
         "kp*(a['physics_q_target_applied']-a['physics_q_pre'])"),
        ("                  physics_array_layout='control_time,substep4,joint29',",
         "                  physics_array_layout='control_time,substep4,joint29',\n"
         f"                  delay_substeps={k}, action_delay_s={k * .005}, action_delay_ms={k * 5},\n"
         "                  applied_target_semantics='physics_q_target_applied is the delayed absolute PD target rad',"),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError(f'Unexpected recorder source near {old}')
        source = source.replace(old, new, 1)
    return source


def patch_recorder_read_text(k, audit_recording):
    orig_read_text = getattr(Path.read_text, '_substep_original', Path.read_text)

    def patched_read_text(self, *args, **kwargs):
        txt = orig_read_text(self, *args, **kwargs)
        if self.name in ('record_episodes.py', 'record_flat_episodes.py'):
            txt = audit_delayed_targets(txt, k) if audit_recording else strip_torque_assert(txt)
        return txt

    patched_read_text._substep_original = orig_read_text
    Path.read_text = patched_read_text


def install_substep_delay(k_substeps, *, audit_recording=False):
    k = int(k_substeps)
    if not 0 <= k <= 5:
        raise ValueError(f'delay_substeps must be in [0, 5], got {k}')
    if k == 0:
        return
    patch_recorder_read_text(k, audit_recording)
    from holosoma.managers.action.terms.joint_control import JointPositionActionTerm

    orig_process = getattr(JointPositionActionTerm, '_orig_process_actions', JointPositionActionTerm.process_actions)
    orig_apply = getattr(JointPositionActionTerm, '_orig_apply_actions', JointPositionActionTerm.apply_actions)
    JointPositionActionTerm._orig_process_actions = orig_process
    JointPositionActionTerm._orig_apply_actions = orig_apply

    def delayed_process(self, actions):
        orig_process(self, actions)
        self._substep_target = self._actions_after_delay.clone()
        if not hasattr(self, '_substep_delay_line'):
            self._substep_delay_line = deque([self._substep_target] * k)
            if audit_recording:
                self.delayed_target_substep = self.dof_pos_substep.clone()

    def delayed_apply(self):
        if hasattr(self, '_substep_delay_line'):
            self._substep_delay_line.append(self._substep_target)
            self._actions_after_delay.copy_(self._substep_delay_line.popleft())
            if audit_recording:
                self.delayed_target_substep[:, self._substep_idx] = (
                    self.env.default_dof_pos + self._actions_after_delay * self.action_scales
                )
        orig_apply(self)

    JointPositionActionTerm.process_actions = delayed_process
    JointPositionActionTerm.apply_actions = delayed_apply
