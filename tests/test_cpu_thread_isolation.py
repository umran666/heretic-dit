"""Test paths that select CPU thread counts must not contaminate later tests."""
import torch

INITIAL_THREADS = torch.get_num_threads()


def test_a_mutating_global_threads_is_contained():
    torch.set_num_threads(3 if INITIAL_THREADS == 8 else 8)


def test_b_next_test_keeps_the_original_cpu_resource_setting():
    assert torch.get_num_threads() == INITIAL_THREADS
