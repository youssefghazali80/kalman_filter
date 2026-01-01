import numpy as np
import matplotlib.pyplot as plt



# Function that compute the prediction step of the kalman filter.
def prediction_step(past_mean , sigh , past_covariance, Simga_p ):

    # Calculate the predicted mean.
    predicted_mean  = sigh @ past_mean
    # Calculate the predicted covariance. 
    predicted_covariance =  Simga_p + sigh @ past_covariance @ sigh.T
    # Return The predicted mean and the covariance.
    return predicted_mean , predicted_covariance



# Function that compute the prediction step the kalman filter.
def correction_step (predicted_mean,predicted_covariance ,  kalman_gain , phi, measurment):
    # FIX: Reshape measurement to (2,1) so it matches predicted_mean.
    measurment = measurment.reshape(-1, 1)

    # Compute the new mean and the new covariance. 
    updated_mean = predicted_mean + kalman_gain @ (measurment - phi @ predicted_mean)
    height, width = updated_mean.shape
    identity_matrix = np.eye(height)
    updated_covariance = (identity_matrix - kalman_gain @ phi) @ predicted_covariance

    # Return the updated mean and the updated covariance. 
    return updated_mean , updated_covariance

# Function the compute  
def kalman_filter (initial_state ,sigh , Sigma_p , phi , sigma_m ,measurments):
    # Get how many measurment we have to know the number of states that we will simulate. 
    number_of_measurments, _ = measurments.shape
    current_mean = initial_state
    # We tryed two option one initializing the covariance by the sigma_p or by higher value
    # The higher value produced more reasonable result because by increasing the covariance
    # we say that we dont trust the initial states too much so that allow to faster convergence
    
    #current_covariance = Sigma_p
    current_covariance = np.eye(6) * 10
    # Now we will create the np array in which we will save means at each time step.
    means = np.empty ((number_of_measurments , 6,1))
    covariances = np.empty ((number_of_measurments , 6 , 6))

    for i  in range (number_of_measurments):
        # Apply the prediction step.
        predicted_mean, predicted_covariance = prediction_step (current_mean,sigh,current_covariance ,Sigma_p)

        # Check if the measurment is valid.
        if not np.isnan(measurments[i]).any():
            
            # Compute Kalman Gain
            Temp = np.linalg.inv(sigma_m + phi @ predicted_covariance @ phi.T)
            K = predicted_covariance @ phi.T @ Temp
        
            # Compute Correction Step
            updated_mean, updated_covariance = correction_step(predicted_mean, predicted_covariance, K, phi, measurments[i])
            
        else:
            # Data is missing (NaN). use the prediction only to update our mean.
            updated_mean = predicted_mean
            updated_covariance = predicted_covariance        
        # Append The means and the covariance.
        means[i] = updated_mean
        covariances[i] = updated_covariance
        current_mean = updated_mean
        current_covariance = updated_covariance
    return  means ,  covariances

# Function to visualize the filtered estimates and the measured states
def Visualize (means , observations):
    
    # 1. Extract the estimated positions from the state vector
    # means shape is (N, 6, 1), so we take all N, index 0 (x) and index 1 (y)
    estimated_x = means[:, 0, 0]
    estimated_y = means[:, 1, 0]
    
    # 2. Extract the noisy observations.
    # observations shape is (N, 2).
    observed_x = observations[:, 0]
    observed_y = observations[:, 1]
    
    # 3. Plot X-Y Trajectory.
    plt.figure(figsize=(10, 6))
    
    # Plot the noisy measurements as gray dots.
    plt.plot(observed_x, observed_y, c='gray',  linewidth=2, label='Noisy Observations' )
    
    # Plot the Kalman Filter estimate as a red line.
    plt.plot(estimated_x, estimated_y, c='red', linewidth=2, label='Kalman Filter Estimate')
    
    # Add start and end markers for clarity.
    plt.scatter(estimated_x[0], estimated_y[0], c='green', marker='o', s=100, label='Start')
    plt.scatter(estimated_x[-1], estimated_y[-1], c='blue', marker='x', s=100, label='End')

    # Edit the details of the plot.
    plt.title('Kalman Filter Trajectory Tracking')
    plt.xlabel('Position X')
    plt.ylabel('Position Y')
    plt.legend()
    plt.grid(True)
    
    # Show the plot
    plt.show()


# Function that implements the extended Kalman filter. 
def fixed_lag_kalman_filter(initial_state ,sigh , Sigma_p , phi , Sigma_m ,measurments):
    number_of_measurments, _ = measurments.shape
    # To deal with the first six states we will run normal kalman filter for the first six elements 
    # To get the values.

    first_means , first_covariances = kalman_filter(initial_state, sigh, Sigma_p, phi, Sigma_m, measurments[:6,:])
    
     # Now we will create the np array in which we will save means at each time step.
    means = np.empty ((number_of_measurments ,6,1))
    covariances = np.empty ((number_of_measurments , 6 , 6))
    
    # Save the first state which is the initial state manually becuase it will be skipped by the loop.
    means[0] = first_means[0]
    covariances[0] = first_covariances[0]
    #  Reverse the first mean to make it ready for the calculations.
    first_means = np.flip(first_means, axis=0)
    first_means = first_means.reshape(36,1)
    # Get how many measurment we have to know the number of states that we will simulate. 
    number_of_measurments, _ = measurments.shape
    current_mean = first_means
    print ("The shape is ",current_mean.shape)  
    

    # Now we will create our new sigh for the fixed lag system.
    fixed_lag_sigh = np.zeros((36,36))
    fixed_lag_sigh[0:6,0:6] = sigh
    fixed_lag_sigh[6:12,0:6] = np.eye(6)
    fixed_lag_sigh[12:18,6:12] = np.eye(6)
    fixed_lag_sigh[18:24,12:18] = np.eye(6)
    fixed_lag_sigh[24:30, 18:24] = np.eye(6)
    fixed_lag_sigh[30:36, 24:30] = np.eye(6)

    # Implementing the new phi of the system
    fixed_lag_phi = np.zeros((2,36))
    fixed_lag_phi[:,0:6] = phi

    # Implementing the new Sigma_p 
    fixed_lag_Sigma_p = np.zeros((36,36))
    fixed_lag_Sigma_p[:6,:6] = Sigma_p
    current_covariance = fixed_lag_Sigma_p

    # Implementing the new Sigma_m which is the same as Sigma_m 
    fixed_lag_Sigma_m = Sigma_m

    for i in range (6,number_of_measurments):
        # Apply the prediction step of the filter
        predicted_means, predicted_covariances = prediction_step(current_mean,fixed_lag_sigh,current_covariance,fixed_lag_Sigma_p)
        
        # Check if the measurments are Valid. 
        if not np.isnan(measurments[i]).any():
             # Compute Kalman Gain.
            Temp = np.linalg.inv(fixed_lag_Sigma_m + fixed_lag_phi @ predicted_covariances @ fixed_lag_phi.T)
            K = predicted_covariances @ fixed_lag_phi.T @ Temp
        
            # Compute Correction Step.
            updated_mean, updated_covariance = correction_step(predicted_means, predicted_covariances, K, fixed_lag_phi, measurments[i])
            
        else:
            # Data is missing (NaN). use the prediction only to update our mean.
            updated_mean = predicted_means
            updated_covariance = predicted_covariances 
        
        # Append The means and the covariance.
        means[i-5] = updated_mean[30:]
        covariances[i-5] = updated_covariance[30:36,30:36]
        current_mean = updated_mean
        current_covariance = updated_covariance


    # Save the remaining Covariances ---

    # We loop backwards from Lag 4 down to Lag 0
    # (We skip Lag 5 because it was already saved inside your main loop)
    for lag in range(4, -1, -1):
    
        # 1. calculate where this block lives in the 36x36 matrix
        # Lag 0 is at 0:6, Lag 1 is at 6:12, ... Lag 4 is at 24:30
        start = lag * 6
        end   = (lag + 1) * 6
        
        # 2. Extract the 6x6 diagonal block
        block_cov = current_covariance[start:end, start:end]
        
        # 3. Save to the correct spot in your storage array
        # Logic: If the loop stopped at index 'i', and we are saving Lag 4,
        # it belongs at index 'i - 4'.
        save_index = i - lag
        
        covariances[save_index] = block_cov

    # Reshape the remaining means to be appended to the means as this values will not have enough future values to 
    # used in their measurments.
    last_means = current_mean.reshape(6,6,1)
    last_means = np.flip(last_means,axis = 0)
    # Append the reamining means to the saved means 
    means[i-4:number_of_measurments] =  last_means [1:6]

    return means, covariances


    



def main():
    # Load observations # 1
    observations = np.load ('Sheet07\data\data\observations.npy')

 
    # TASK 1
    d_t = 0.1     # time step  = 0.1 seconds.

    # Implement the state transition matrix
    sigh = np.array (
       [[1,  0,  d_t,    0,    (d_t ** 2)/2,            0],
        [0,  1,   0,     d_t,   0,           (d_t ** 2)/2],
        [0,  0,   1,     0,     d_t,                    0],
        [0 , 0,   0,     1,     0,                    d_t],
        [0 , 0,   0,     0,     1,                      0],
        [0 , 0,   0,     0,     0,                      1]], dtype = float )
    
    # Implement the covariance matrix for the prediction 
    sp = 0.001                  # prediction noise parameter.
    Sigma_p = np.eye(6)                
    Sigma_p =  Sigma_p * sp      

    # Implement the measurment matrix
    phi = np.array ([
        [1, 0, 0, 0,  0, 0],
        [0, 1, 0, 0,  0, 0]
    ])

    # Implement the covariance matrix for the correction
    sm = 0.05       # Measurment noise parameter
    Sigma_m = np.eye(2).astype(np.float64)
    Sigma_m = Sigma_m * sm    

    # Implement the initial states.
    x0 = np.array ([
        [-10],
        [-150],
        [1],
        [-2],
        [0],
        [0]

    ])

    # Now apply the kalman filter function.

    means , _ = kalman_filter(x0, sigh, Sigma_p, phi, Sigma_m, observations)
    Visualize (means , observations)

    # TASK 2    
    means, _ = fixed_lag_kalman_filter(x0, sigh, Sigma_p, phi, Sigma_m, observations)
    Visualize (means , observations)
    

    # TASK 3

if __name__ == "__main__":
    main()
