import numpy as np
import math
def attribution(values):
 out=np.zeros((3,3))
 for i in range(3):
  for mask in range(8):
   if mask & (1<<i):continue
   n=mask.bit_count();out[i]+=math.factorial(n)*math.factorial(2-n)/6*(values[mask | (1<<i)]-values[mask])
 return out

def static_state(robot,command,bias,compliance,mass,base):
 target=command+bias;q=target.copy();previous_quantized=None
 if np.any(q<robot.limits[:,0]) or np.any(q>robot.limits[:,1]):raise RuntimeError('Fixed offset exceeds hard joint limits')
 for iteration in range(40):
  t,actual=robot.read(q,base);torque=robot.payload_torque(mass)
  next_q=target+compliance*torque;residual=float(np.max(np.abs(actual-next_q)))
  if mass==0 or residual<3e-7 or np.max(np.abs(next_q-q))<2e-10 or (previous_quantized is not None and np.array_equal(actual,previous_quantized)):
   if residual>4e-7:raise RuntimeError(f'Equilibrium residual {residual}')
   return t,actual,torque,iteration+1,residual
  if np.any(next_q<robot.limits[:,0]) or np.any(next_q>robot.limits[:,1]):raise RuntimeError('Perturbation exceeds hard joint limits')
  previous_quantized=actual.copy();q=next_q
 raise RuntimeError('Static compliance iteration failed')

