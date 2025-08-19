

import numpy as np
import torch
import torch.nn as nn 
import torch.nn.functional as F
import scipy

# Reproducibility
torch.manual_seed(42)
torch.cuda.manual_seed(42)
# torch.set_default_dtype(torch.float32)
# torch.set_default_dtype(torch.float64)


# GPU Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CNNTrajectoryEmbedder(nn.Module):
	"""
	A 1D CNN for embedding trajectories into a fixed-size vector.

	This network is designed to process trajectories where each trajectory is
	an m x n array. It treats 'm' as the number of channels (features) and
	'n' as the sequence length (time).

	The architecture consists of a series of convolutional blocks followed by
	global average pooling and a final MLP head.
	"""
	def __init__(self,
				 in_channels: int,
				 embedding_dim: int,
				 channel_list: list = [64, 128, 256],
				 kernel_size: int = 3,
				 use_pooling: bool = True):
		"""
		Initializes the CNNTrajectoryEmbedder.

		Args:
			in_channels (int): The number of features in the input trajectory (m).
			embedding_dim (int): The dimension of the final output embedding.
			channel_list (list): A list of integers specifying the number of
								 output channels for each convolutional block.
								 The length of the list determines the depth.
			kernel_size (int): The size of the convolutional kernel.
			use_pooling (bool): If True, adds a MaxPool1d layer after each
								convolutional block to downsample the sequence.
		"""
		super().__init__()
		
		layers = []
		current_channels = in_channels

		# --- 1. Convolutional Backbone ---
		for out_channels in channel_list:
			block = []
			block.append(nn.Conv1d(in_channels=current_channels,
								   out_channels=out_channels,
								   kernel_size=kernel_size,
								   padding='same')) # 'same' padding keeps length constant
			block.append(nn.BatchNorm1d(out_channels))
			block.append(nn.SiLU()) # SiLU (Swish) is a modern, effective activation
			
			if use_pooling:
				# Downsample the time dimension by a factor of 2
				block.append(nn.MaxPool1d(kernel_size=2, stride=2))
			
			layers.append(nn.Sequential(*block))
			current_channels = out_channels

		self.conv_backbone = nn.Sequential(*layers)

		# --- 2. Global Pooling Layer ---
		# This will pool over the entire time dimension, resulting in a
		# fixed-size output regardless of the initial trajectory length.
		self.pooling = nn.AdaptiveAvgPool1d(1)

		# --- 3. Final MLP Head ---
		# Projects the pooled features to the final embedding dimension.
		self.mlp_head = nn.Sequential(
			nn.Linear(current_channels, current_channels // 2),
			nn.SiLU(),
			nn.Linear(current_channels // 2, embedding_dim)
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		"""
		Forward pass of the embedder.

		Args:
			x (torch.Tensor): Input batch of trajectories.
							  Shape: (Batch, Features, Time) -> (B, m, n)

		Returns:
			torch.Tensor: The embedding vector for each trajectory.
						  Shape: (Batch, embedding_dim)
		"""
		# 1. Pass through convolutional backbone
		# x shape: (B, m, n)
		x = self.conv_backbone(x)
		# x shape after convs: (B, last_channel, n_reduced)

		# 2. Apply global average pooling
		x = self.pooling(x)
		# x shape after pooling: (B, last_channel, 1)

		# 3. Flatten for the MLP head
		x = x.squeeze(-1) # Remove the last dimension of size 1
		# x shape after squeeze: (B, last_channel)

		# 4. Pass through the final MLP head
		embedding = self.mlp_head(x)
		# embedding shape: (B, embedding_dim)
		
		return embedding




class MLP_Init(nn.Module):
	def __init__(self, inp_dim, hidden_dim, out_dim):
		super(MLP_Init, self).__init__()
		
		# MC Dropout Architecture
		self.mlp = nn.Sequential(
			nn.Linear(inp_dim, hidden_dim),
			# nn.BatchNorm1d(hidden_dim),
			nn.LayerNorm(hidden_dim),
			nn.ReLU(),

			nn.Linear(hidden_dim, hidden_dim),
			# nn.BatchNorm1d(hidden_dim),
			nn.LayerNorm(hidden_dim),
			nn.ReLU(),
			
			nn.Linear(hidden_dim, out_dim),
		)
	
	def forward(self, x):
		out = self.mlp(x)
		return out
	


class learned_qp_surrogate(nn.Module):

	def __init__(self,num_batch, num, t, mlp_inp, mlp_pred, cnn_emb):
		super(learned_qp_surrogate, self).__init__()

		
		self.num_batch = num_batch
		self.num = num
		self.nvar = self.num
		self.t = t
		self.mlp_inp = mlp_inp 
		self.mlp_pred = mlp_pred
		self.cnn_emb = cnn_emb
		
		self.t_fin = num*t 
		self.rho = 1.0
		self.rho_projection = 1.0
		self.A_projection = torch.eye(2*self.num, device = device)
		self.nvar = self.num
		
		self.P = torch.eye(self.num, device = device)
		self.P_v = torch.diff(self.P, axis = 0)/t 
		self.P_a = torch.diff(self.P_v, axis = 0)/t
		self.P_j = torch.diff(self.P_a, axis = 0)/t
		self.num_v = self.num-1 
		self.num_a = self.num_v-1
		self.num_j = self.num_a-1
		self.maxiter = 15
		self.A_eq_x = torch.vstack(( self.P[0], self.P_v[0], self.P_a[0], self.P[-1]  ))
		self.A_eq_y = torch.vstack(( self.P[0], self.P_v[0], self.P_a[0], self.P[-1]  ))
		

		self.A_p = torch.vstack(( self.P, -self.P  ))
		
		self.A_v = torch.vstack(( self.P_v, -self.P_v  ))
		self.A_a = torch.vstack(( self.P_a, -self.P_a  ))
		self.A_j = torch.vstack(( self.P_j, -self.P_j  ))
		# self.A_pos = torch.vstack(( self.P_pos, -self.P_pos  ))
		self.A_control_x = torch.vstack(( self.A_v, self.A_a, self.A_j))
		self.A_control_y = torch.vstack(( self.A_p, self.A_v, self.A_a, self.A_j))
		
		self.num_constraints_x = self.A_control_x.size(dim = 0) 
		self.num_constraints_y = self.A_control_y.size(dim = 0) 
			
		###################
		
		self.vel_min = 0.0
		self.vel_max = 30.0

		self.acc_min = -6.0
		self.acc_max = 6.0

		self.jerk_min = -6.0
		self.jerk_max = 6.0

		self.rcl_loss = nn.MSELoss()
		self.compute_feasible_control_batch = torch.vmap(self.compute_feasible_control, in_dims = (0, 0, 0, 0, 0, 0)  )


	

	def compute_feasible_control(self, b_eq_x, b_eq_y, s_x, s_y, lamda_x, lamda_y, x_traj_predicted, y_traj_predicted, y_lb, y_ub):

		
		b_vel = torch.hstack(( self.vel_max*torch.ones(self.num_v  , device = device), -self.vel_min*torch.ones(self.num_v  , device = device)     ))
		b_acc = torch.hstack(( self.acc_max*torch.ones(self.num_a  , device = device), -self.acc_min*torch.ones(self.num_a  , device = device)     ))
		b_jerk = torch.hstack(( self.jerk_max*torch.ones(self.num_j  , device = device), -self.jerk_min*torch.ones(self.num_j  , device = device)     ))		
		b_control_x = torch.hstack(( b_vel, b_acc, b_jerk))

		b_lane = torch.hstack(( y_ub*torch.ones(self.num_v  , device = device), -y_lb*torch.ones(self.num_v  , device = device)     ))

		b_control = torch.hstack(( b_control_vel, b_control_steer   ))

		# A_mat = A_mat_vec.reshape(2*self.nvar, 2*self.nvar)	
  

		# print(control_samples.size())

		b_control_aug = b_control-s
		
		cost = self.rho_projection*torch.mm(self.A_projection.T, self.A_projection)+self.rho*torch.mm(self.A_control.T, self.A_control)

		cost_mat = torch.vstack([torch.hstack([cost, self.A_eq.T]), torch.hstack([self.A_eq, torch.zeros((self.A_eq.shape[0], self.A_eq.shape[0]), device=device)])])
		lincost = -lamda-self.rho_projection*self.A_projection.T @ control_predicted-self.rho*self.A_control.T @ b_control_aug
	
		sol = torch.linalg.solve(cost_mat, torch.hstack(( -lincost, b_eq )))
		
		control_projected = sol[0: 2*self.nvar]
  
		s = torch.maximum( torch.zeros(self.num_constraints, device = device), -self.A_control @ control_projected+b_control  )
		res_vec = self.A_control @ control_projected-b_control+s

		res_norm = torch.linalg.norm(res_vec)

		lamda = lamda-self.rho*self.A_control.T @ res_vec

		return control_projected, s, res_norm, lamda 

	

