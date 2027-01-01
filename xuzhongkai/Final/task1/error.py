"""Compare hardware-format predictions to the same dot product with float scales."""
from pathlib import Path
import numpy as np

data = np.load(Path(__file__).with_name('gate.npz'))
scale = data['sx'].astype(float) * data['sw'].flatten()
dot = data['w'].astype('int64') @ data['x']
mult = np.rint(2**24 * scale).astype('int64')
fixed = np.clip(dot * mult // 65536, -32768, 32767)
err = abs(dot * scale - fixed / 256)
print('First row: integer, float, fixed:', dot[0], dot[0]*scale[0], fixed[0])
print('Multiplier range:', mult.min(), mult.max())
print('Max absolute error:', err.max(), 'MAE:', err.mean())
