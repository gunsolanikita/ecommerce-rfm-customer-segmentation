from src.prediction import predict_customer_segment


cluster, persona = predict_customer_segment(
    recency=10,
    frequency=15,
    monetary=8000
)

print("Predicted Cluster:", cluster)
print("Customer Persona:", persona)