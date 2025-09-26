import requests

# Use the correct port where your server is running
url = "http://127.0.0.1:8080/add"  # <-- change to 8080 if using Waitress

data = {
    "question": "What is Metallurgy?",
    "answer": "Metallurgy is the study of metals."
}

response = requests.post(url, json=data)
print(response.json())
