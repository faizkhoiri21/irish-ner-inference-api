from locust import HttpUser, task, between

class MyUser(HttpUser):
    wait_time = between(1, 2)

    @task
    def predict(self):
        self.client.post("/predict", json={
            "text": "Gubernur Jawa Barat meresmikan proyek senilai Rp 10 miliar."
        })

print("Task Running")