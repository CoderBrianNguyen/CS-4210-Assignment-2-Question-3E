#-------------------------------------------------------------------------
# AUTHOR: Brian Nguyen
# FILENAME: knn.py
# SPECIFICATION: Used KNN to classify emails and calculate the error rate of the classification
# FOR: CS 4210- Assignment #2
# TIME SPENT: 2 days
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd

#Reading the data in a csv file using pandas
db = []
df = pd.read_csv('email_classification.csv')
for _, row in df.iterrows():
    db.append(row.tolist())

errorCount = 0
#Loop your data to allow each instance to be your test set
for i in db:

    #Add the training features to the 20D array X removing the instance that will be used for testing in this iteration.
    #For instance, X = [[1, 2, 3, 4, 5, ..., 20]].
    #Convert each feature value to float to avoid warning messages
    #--> add your Python code here

    #As we cannot list out the variables, we need to have them in float values using map function
    #It would be impractical to try and do this manually like in the other programming questions due to high variance in possibilities
    #List comprehension is used here to avoid float problems
    X = [list(map(float, j[:-1])) for j in db if j != i]

    #Transform the original training classes to numbers and add them to the vector Y.
    #Do not forget to remove the instance that will be used for testing in this iteration.
    #For instance, Y = [1, 2, ,...].
    #Convert each feature value to float to avoid warning messages
    #--> add your Python code here

    #Here we can have this dictionary to convert the classes to numbers due to low number of choices
    yConvert = {'spam': 0, 'ham': 1}
    #Again, list comprehension is to loop
    #We could use the traditional for j in db in a for loop but value errors pop up without the comprehension due to inconsistent lengths
    Y = [yConvert[j[-1]] for j in db if j != i]

    #Store the test sample of this iteration in the vector testSample
    #--> add your Python code here

    #More list comprehension, not what I would use but due to value errors this is better
    testSample = list(map(float, i[:-1]))

    #Fitting the knn to the data using k = 1 and Euclidean distance (L2 norm)
    #--> add your Python code here
    clf = KNeighborsClassifier(n_neighbors = 1, metric= 'euclidean', p = 2)

    #Use your test sample in this iteration to make the class prediction. For instance:
    #class_predicted = clf.predict([[1, 2, 3, 4, 5, ..., 20]])[0]
    #--> add your Python code here
    clf.fit(X, Y)
    classPredicted = clf.predict([testSample])[0]

    #Compare the prediction with the true label of the test instance to start calculating the error rate.
    #--> add your Python code here
    if classPredicted != yConvert[i[-1]]:
        errorCount += 1

#Print the error rate
#--> add your Python code here
errorRate = errorCount / len(db)
print("Error rate:", errorRate)






