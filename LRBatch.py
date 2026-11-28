import numpy as np
import matplotlib.pyplot as plt





def BLRGD(x,y,epochs,eta):
    w = np.random.rand(1)[0]   #initial weight we start with
    b = np.random.rand(1)[0]

    for update in range(epochs):
        y_hat = (w * x) + b 
        w = w - eta * ( (y_hat - y) @ x) / len(x)
        b= b - eta * (np.mean(y_hat - y)) #mean method here because in w we have to solve things manually  

        costVal = 0.5 * (np.mean((y_hat - y)**2))

        if costVal < 1e-5:  #satisfying error
            yield (-1,w,b,y_hat,costVal)
            break

        yield (update,w,b,y_hat,costVal)




def main(x,y,epochs,eta) -> None: 

    update = 0
    plt.style.use('dark_background')
    plt.figure(figsize = (5,3),dpi = 200)
    ax1 = plt.subplot(1,3,1)
    ax2 = plt.subplot(1,3,2)
    ax3 = plt.subplot(1,3,3,projection = '3d')

    ax1.scatter(x, y, color='yellow', alpha=0.3, s=3)
    ax1.set_xlabel('featues')
    ax1.set_ylabel('labels')
    ax2.set_ylabel('cost')
    ax2.set_xlabel('updates')
    ax3.set_zlabel('cost')
    ax3.set_ylabel('Bias')
    ax3.set_xlabel('weight')


    update = 0
    for i,w,b, y_hat, cost in BLRGD(x, y, epochs, eta):
        if (i == epochs - 1) or (i == -1):
            ax1.plot(x, y_hat, label='Fitted line', alpha=0.9, color='green')
            ax2.plot(update, cost, 'r.', alpha=0.8)
            ax3.plot(w, b, cost, 'r.', color='red')
            plt.pause(0.1)
        else:
            if update % 20 == 0:  # Plot every 50th line so the scatter stays visible
                ax1.plot(x, y_hat, alpha=0.3, color='grey')
                plt.pause(0.1)

            
                ax2.plot(update, cost, 'b.', alpha=0.5)
                plt.pause(0.1)

                ax3.plot(w, b, cost, 'b.', color='yellow')
                plt.pause(0.1)

            update += 1

    ax1.legend()
    plt.show()



#Data initialization
means = [4,10]
cov_matrix = [[20,15],[15,20]]
samples = 500
data = np.random.multivariate_normal(means,
                                     cov_matrix,
                                     samples)
print('Feature 1','Feature 2')
print(data)
# print(np.sum(data[:,0])/100)
# print(np.sum(data[:,1])/100)

x = data[:,0]
y = data[:,1]

epochs = 1000
eta = 0.01
main(x,y,epochs,eta)










