import numpy as np
import pytest

from kv_layout_lab import basis, offsets, verify


@pytest.mark.parametrize("shape", [(1, 1, 1, 128), (2, 4, 8, 128), (4, 8, 2, 256)])
def test_bit_map_matches_axis_permutation_and_jax(shape):
    columns = basis(*shape)
    predicted = offsets(list(columns.values()))
    reference = np.arange(len(predicted)).reshape(2, *shape).transpose(1, 2, 3, 0, 4)
    np.testing.assert_array_equal(
        reference.ravel()[predicted], np.arange(len(predicted))
    )
    assert verify(*shape)["checked_elements"] == len(predicted)


def test_rejects_nonbinary_and_padded_axes():
    for shape in [(1, 3, 8, 128), (1, 1, 8, 64), (0, 1, 8, 128)]:
        with pytest.raises(ValueError):
            basis(*shape)
