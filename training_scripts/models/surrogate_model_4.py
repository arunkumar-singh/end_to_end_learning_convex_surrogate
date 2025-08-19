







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

	def __init__(self,num_batch, num, t, mlp_inp, mlp_steer_enc, mlp_vel_enc, mlp_pred, cnn_emb):
		super(learned_qp_surrogate, self).__init__()

		
		self.num_batch = num_batch
		self.num = num
		self.nvar = self.num
		self.t = t
		self.mlp_inp = mlp_inp 
		self.mlp_steer_enc = mlp_steer_enc 
		self.mlp_vel_enc = mlp_vel_enc 
		self.mlp_pred = mlp_pred
		self.cnn_emb = cnn_emb
		
		self.t_fin = num*t 
		self.rho = 1.0
		self.rho_projection = 1.0
		self.A_projection = torch.eye(2*self.num, device = device)
		self.nvar = self.num
		
		self.P_vel = torch.eye(self.num, device = device)
		self.P_acc = torch.diff(self.P_vel, axis = 0)/t 
		self.P_jerk = torch.diff(self.P_acc, axis = 0)/t 
		self.num_acc = self.num-1 
		self.num_jerk = self.num_acc-1
		self.maxiter = 15
		self.A_eq_vel = self.P_vel[0].reshape(1, self.num)


		self.A_vel = torch.vstack(( self.P_vel, -self.P_vel  ))
		self.A_acc = torch.vstack(( self.P_acc, -self.P_acc  ))
		self.A_jerk = torch.vstack(( self.P_jerk, -self.P_jerk  ))
		# self.A_pos = torch.vstack(( self.P_pos, -self.P_pos  ))
		self.A_control_vel = torch.vstack(( self.A_vel, self.A_acc, self.A_jerk))
		self.num_constraints_vel = self.A_control_vel.size(dim = 0) 
	
		self.P_steer = torch.eye(self.num, device = device)
		self.P_steerdot = torch.diff(self.P_steer, axis = 0)/t 
		self.P_steerddot = torch.diff(self.P_steerdot, axis = 0)/t 
		self.num_steerdot = self.num-1 
		self.num_steerddot = self.num_steerdot-1
		self.A_eq_steer = self.P_steer[0].reshape(1, self.num)

		self.A_steer = torch.vstack(( self.P_steer, -self.P_steer  ))
		self.A_steerdot = torch.vstack(( self.P_steerdot, -self.P_steerdot  ))
		self.A_steerddot = torch.vstack(( self.P_steerddot, -self.P_steerddot  ))
		self.A_control_steer = torch.vstack(( self.A_steer, self.A_steerdot, self.A_steerddot))
		self.num_constraints_steer = self.A_control_steer.size(dim = 0) 

		self.A_eq = torch.block_diag(self.A_eq_vel, self.A_eq_steer)
		self.A_control = torch.block_diag( self.A_control_vel, self.A_control_steer  )
		self.num_constraints = self.num_constraints_vel+self.num_constraints_steer
		
		###################
		
		self.vel_min = 0.0
		self.vel_max = 30.0

		self.acc_min = -6.0
		self.acc_max = 6.0

		self.jerk_min = -6.0
		self.jerk_max = 6.0


		self.steer_min = -0.8
		self.steer_max = 0.8

		self.steerdot_min = -1.0
		self.steerdot_max = 1.0

		self.steerddot_min = -1.0
		self.steerddot_max = 1.0


		self.rcl_loss = nn.MSELoss()
		self.compute_feasible_control_batch = torch.vmap(self.compute_feasible_control, in_dims = (0, 0, 0, 0, 0, 0)  )


	def compute_boundary_vec(self, steer_init, vel_init):

		steer_init_vec = steer_init*torch.ones((self.num_batch, 1), device = device)
		vel_init_vec = vel_init*torch.ones((self.num_batch, 1), device = device)
		
		b_eq = torch.hstack(( vel_init_vec,  steer_init_vec ))
		  
		return b_eq 
	

	def compute_feasible_control(self, vel_samples, steer_samples, b_eq, s, lamda, control_predicted):

		control_samples = torch.hstack(( vel_samples, steer_samples  ))
	 
		b_steer = torch.hstack(( self.steer_max*torch.ones(self.num  , device = device), -self.steer_min*torch.ones(self.num, device = device)     ))
		b_steerdot = torch.hstack(( self.steerdot_max*torch.ones( self.num_steerdot  , device = device), -self.steerdot_min*torch.ones(self.num_steerdot  , device = device)     ))
		b_steerddot = torch.hstack(( self.steerddot_max*torch.ones(self.num_steerddot  , device = device), -self.steerddot_min*torch.ones(self.num_steerddot  , device = device)     ))		
		b_control_steer = torch.hstack(( b_steer, b_steerdot, b_steerddot  ))

		b_vel = torch.hstack(( self.vel_max*torch.ones(self.num  , device = device), -self.vel_min*torch.ones(self.num  , device = device)     ))
		b_acc = torch.hstack(( self.acc_max*torch.ones(self.num_acc  , device = device), -self.acc_min*torch.ones(self.num_acc  , device = device)     ))
		b_jerk = torch.hstack(( self.jerk_max*torch.ones(self.num_jerk  , device = device), -self.jerk_min*torch.ones(self.num_jerk  , device = device)     ))		
		b_control_vel = torch.hstack(( b_vel, b_acc, b_jerk))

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

	

	def compute_projection(self, lamda, s, vel_init, steer_init, steer_samples, vel_samples, control_predicted):
	 				
		b_eq = self.compute_boundary_vec(steer_init, vel_init)

		accumulated_res_primal_list = [] 

		accumulated_res_fixed_point_list= []


		for i in range(0, self.maxiter):

			lamda_prev = lamda.clone() 
			s_prev = s.clone()
			control_projected, s, res_norm, lamda = self.compute_feasible_control_batch(vel_samples, steer_samples, b_eq, s, lamda, control_predicted)
	 
			primal_residual = res_norm 
			fixed_point_residual = torch.linalg.norm(s_prev-s, dim = 1)+torch.linalg.norm(lamda_prev-lamda, dim = 1)
			

			accumulated_res_primal_list.append(primal_residual)
			accumulated_res_fixed_point_list.append(fixed_point_residual)

		
		res_primal_stack = torch.stack(accumulated_res_primal_list )
		res_fixed_point_stack = torch.stack(accumulated_res_fixed_point_list )
		accumulated_res_fixed_point = torch.sum(res_fixed_point_stack, dim = 0)/self.maxiter	
		accumulated_res_primal = torch.sum(res_primal_stack, dim = 0)/(self.maxiter)

		return control_projected, res_primal_stack, res_fixed_point_stack, accumulated_res_primal, accumulated_res_fixed_point
	


	def decoder_function(self, inp_norm, steer_norm, vel_norm, steer_init, vel_init, vel_samples, steer_samples):
	 
		
		# steer_emb = self.mlp_steer_enc(steer_norm)
		# vel_emb = self.mlp_vel_enc(steer_norm)
		
		control_samples = torch.hstack(( vel_samples, steer_samples  ))
		control_samples = control_samples.reshape(self.num_batch, 2, self.num)
		control_emb = self.cnn_emb(control_samples)
		state_emb = self.mlp_inp(inp_norm)
		
		emb_aug = torch.hstack(( state_emb, control_emb   ))

		neural_output_batch = self.mlp_pred(emb_aug)
  
		lamda = neural_output_batch[:, 0: 2*self.nvar]

		s = neural_output_batch[:, 2*self.nvar: 2*self.nvar+self.num_constraints]
		
		control_predicted =  neural_output_batch[:, 2*self.nvar+self.num_constraints : 2*self.nvar+self.num_constraints+2*self.num ]

		# A_mat_vec = neural_output_batch[:, 2*self.nvar+self.num_constraints: 2*self.nvar+self.num_constraints+(2*self.nvar)**2]
		# b_vec = neural_output_batch[:, 2*self.nvar+self.num_constraints+(2*self.nvar)**2: 2*self.nvar+self.num_constraints+(2*self.nvar)**2+(2*self.nvar)**2+2*self.nvar]
		
		s = torch.maximum( torch.zeros(( self.num_batch, self.num_constraints ), device = device), s)
		
		control_projected, res_primal_stack, res_fixed_point_stack, accumulated_res_primal, accumulated_res_fixed_point =  self.compute_projection(lamda, s, vel_init, steer_init, steer_samples, vel_samples, control_predicted)	


		return control_projected, res_primal_stack, res_fixed_point_stack, accumulated_res_primal, accumulated_res_fixed_point
	
	def compute_rollouts(self, control_projected):

		x_init = 0.0
		y_init = 0.0

		vel_projected = control_projected[:, 0: self.nvar]
		steer_projected = control_projected[:, self.nvar : 2*self.nvar]

		psidot = (vel_projected/2.5)*torch.tan(steer_projected)

		psi = torch.cumsum(psidot*self.t, dim = 1)
		vx = vel_projected*torch.cos(psi)
		vy = vel_projected*torch.sin(psi)

		x_samples = x_init+torch.cumsum(vx*self.t, dim = 1)
		y_samples = y_init+torch.cumsum(vy*self.t, dim = 1)

		return psi, x_samples, y_samples


	

	def ss_loss(self, accumulated_res_primal, accumulated_res_fixed_point, control_projected, vel_samples, steer_samples):
	 
	
		primal_loss = (0.5 * (torch.mean(accumulated_res_primal)))
		fixed_point_loss = (0.5 * (torch.mean(accumulated_res_fixed_point)))
		control_samples = torch.hstack(( vel_samples, steer_samples  ))

		psi, x_samples, y_samples = self.compute_rollouts(control_projected)

		x_obs = 15.0
		y_obs = 0.0

		obs_constraint = -(x_samples-x_obs)**2-(y_samples-y_obs)**2+3.0**2
		obs_loss = 0.5*torch.mean( torch.linalg.norm(  torch.maximum(torch.zeros(( self.num_batch, self.num  ), device = device), obs_constraint  ), dim = 1) )

		x_constraint = -torch.diff(x_samples, dim = 1)
		x_loss = 0.5*torch.mean( torch.linalg.norm(  torch.maximum(torch.zeros(( self.num_batch, self.num-1  ), device = device), x_constraint  ), dim = 1) )

		y_penalty = y_samples**2-3.0**2
		y_loss = 0.5*torch.mean( torch.linalg.norm(  torch.maximum(torch.zeros(( self.num_batch, self.num  ), device = device), y_penalty  ), dim = 1) )

		goal_penalty = 0.5*torch.mean((x_samples[:, -1]-80)**2)


		aug_penalty = obs_loss#+0.01*goal_penalty
		


		# print(psi.size())


		psi_loss = 0.5*torch.mean( (psi[:, -1])**2  )
		# print(psi[:, -1])

		# psi_loss = 0.5*self.rcl_loss(psi,  torch.zeros((self.num_batch, self.num ), device = device)  )

		proj_loss = 0.5*self.rcl_loss(control_projected, control_samples)
  		
		loss = fixed_point_loss+primal_loss+proj_loss+aug_penalty
		# loss = y_loss

		# loss = fixed_point_loss
		
		return loss, primal_loss, fixed_point_loss, proj_loss, aug_penalty
	


	def forward(self, inp_state, vel_init, steer_init, steer_samples, vel_samples, median_state , iqr_state, median_steer, iqr_steer, median_vel, iqr_vel):

		# Normalize input
		# inp_norm = (inp - self.inp_mean) / self.inp_std
		inp_norm = (inp_state-median_state)/(iqr_state)
		steer_norm = (steer_samples-median_steer)/(iqr_steer)
		vel_norm = (vel_samples-median_vel)/(iqr_vel)
		
		control_projected, res_primal_stack, res_fixed_point_stack, accumulated_res_primal, accumulated_res_fixed_point = self.decoder_function(inp_norm, steer_norm, vel_norm, steer_init, vel_init, vel_samples, steer_samples)
	 
	
		return control_projected, res_primal_stack, res_fixed_point_stack, accumulated_res_primal, accumulated_res_fixed_point
	

	
