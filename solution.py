import numpy as np
import matplotlib.pyplot as plt



# Function that compute the prediction step of the kalman filter.
def prediction_step(current_mean , sigh , current_covariance, Simga_p ):

    # Calculate the predicted mean.
    predicted_mean  = sigh @ current_mean
    # Calculate the predicted covariance. 
    predicted_covariance =  Simga_p + sigh @ current_covariance @ sigh.T
    # Return The predicted mean and the covariance.
    return predicted_mean , predicted_covariance



# Function that compute the prediction step in the kalman filter 
def correction_step (predicted_mean,predicted_covariance ,  kalman_gain , phi, measurment):
    # FIX: Reshape measurement to (2,1) so it matches predicted_mean
    measurment = measurment.reshape(-1, 1)
    # Compute the new mean and the new covariance 
    updated_mean = predicted_mean + kalman_gain @ (measurment - phi @ predicted_mean     )
    identity_matrix = np.eye(6)
    updated_covariance = (identity_matrix - kalman_gain @ phi) @ predicted_covariance

    # Return the updated mean and the updated covariance 
    return updated_mean , updated_covariance

def kalman_filter (initial_state ,sigh , Sigma_p , phi , sigma_m ,measurments  ):
    # Get how many measurment we have to know the number of states that we will simulate. 
    number_of_measurments, _ = measurments.shape
    current_mean = initial_state
    current_covariance = Sigma_p
    # Now we will create the np array in which we will save means at each time step.
    means = np.empty ((number_of_measurments , 6,1))
    covariances = np.empty ((number_of_measurments , 6 , 6))
    for i  in range (number_of_measurments):
        # Apply the prediction step.
        predicted_mean, predicted_covariance = prediction_step (current_mean,sigh,current_covariance ,Sigma_p)

        # Compute the Kalman gain.
        Temp = np.linalg.inv(sigma_m + phi @ predicted_covariance @ phi.T)
        K = predicted_covariance @ phi.T @ Temp
    
        # Compute the correction step. 
        updated_mean, updated_covariance = correction_step(predicted_mean, predicted_covariance, K,phi, measurments[i])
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
    
    # 2. Extract the noisy observations
    # observations shape is (N, 2)
    observed_x = observations[:, 0]
    observed_y = observations[:, 1]
    
    # 3. Plot X-Y Trajectory
    plt.figure(figsize=(10, 6))
    
    # Plot the noisy measurements as gray dots
    plt.scatter(observed_x, observed_y, c='gray', label='Noisy Observations', s=10, alpha=0.6)
    
    # Plot the Kalman Filter estimate as a red line
    plt.plot(estimated_x, estimated_y, c='red', linewidth=2, label='Kalman Filter Estimate')
    
    # Add start and end markers for clarity
    plt.scatter(estimated_x[0], estimated_y[0], c='green', marker='o', s=100, label='Start')
    plt.scatter(estimated_x[-1], estimated_y[-1], c='blue', marker='x', s=100, label='End')

    plt.title('Kalman Filter Trajectory Tracking')
    plt.xlabel('Position X')
    plt.ylabel('Position Y')
    plt.legend()
    plt.grid(True)
    
    # Show the plot
    plt.show()
def main():
    # Load observations # 1
    observations = np.load ('Sheet07\data\data\observations.npy')

 
    # TASK 1

    d_t = 0.1     # time step  = 0.1 seconds.
    # Implement the state transition matrix
    sigh = np.array ([
        [ 1, 0 , d_t , 0 , (d_t ** 2)/2 , 0],
        [ 0, 1 ,  0 ,   d_t ,       0,     (d_t ** 2)/2],
        [ 0, 0, 1, 0, d_t , 0 ],
        [0 , 0 ,0, 1, 0, d_t],
        [0 , 0, 0 ,0 ,1 ,0],
        [0 , 0, 0, 0, 0 , 1]

    ],dtype= float)
    
    # Implement the covariance matrix for the prediction 
    sp = 0.001         #   Predicition noise paramter
    Sigma_p = np.eye(6)          
    Sigma_p =  Sigma_p * sp

    # Implement the measurment  matrix
    phi = np.array ([
        [1 , 0 ,0 , 0 ,  0,  0],
        [0,  1 ,0 , 0 ,  0,  0]
    ])

    # Implement the covariance matrix for the correction
    sm = 0.05       # measurment noise parameter
    Sigma_m = np.eye(2).astype(np.float64)
    Sigma_m = Sigma_m * sm 

    # Implement  the initial states
    x0 = np.array ([
        [-10],
        [-150],
        [1],
        [-2],
        [0],
        [0]

    ])

    # Now apply the kalman filter function
    means , covariances = kalman_filter( x0 , sigh, Sigma_p , phi, Sigma_m, observations )
    Visualize (means , observations)
    # TASK 2

    # TASK 3

if __name__ == "__main__":
    main()
