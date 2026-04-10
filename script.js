let stats = {
    ripe: 0,
    unripe: 0,
    overripe: 0
};

function showTab(tab) {
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    document.getElementById(tab).classList.add("active");
}

// Upload
function uploadImage() {
    let file = document.getElementById("fileInput").files[0];

    let formData = new FormData();
    formData.append("image", file);

    let reader = new FileReader();
    reader.onload = () => {
        document.getElementById("preview").src = reader.result;
    };
    reader.readAsDataURL(file);

    fetch('/predict_upload', {
        method: 'POST',
        body: formData
    })
    .then(res => res.json())
    .then(updateUI);
}

// Camera
const video = document.getElementById("video");

navigator.mediaDevices.getUserMedia({ video: true })
.then(stream => video.srcObject = stream);

function capture() {
    let canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    let ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0);

    let image = canvas.toDataURL();

    fetch('/predict_camera', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: image })
    })
    .then(res => res.json())
    .then(updateUI);
}

// Update UI + Stats
function updateUI(data) {
    document.getElementById("uploadResult").innerText =
        data.ripeness + " | " + data.cultivation;

    document.getElementById("cameraResult").innerText =
        data.ripeness + " | " + data.cultivation;

    if (data.ripeness.includes("Ripe")) stats.ripe++;
    else if (data.ripeness.includes("Unripe")) stats.unripe++;
    else stats.overripe++;

    document.getElementById("ripe").innerText = stats.ripe;
    document.getElementById("unripe").innerText = stats.unripe;
    document.getElementById("overripe").innerText = stats.overripe;
    document.getElementById("total").innerText =
        stats.ripe + stats.unripe + stats.overripe;

    updateChart();
}

// Chart
let chart = new Chart(document.getElementById("chart"), {
    type: 'pie',
    data: {
        labels: ["Ripe", "Unripe", "Overripe"],
        datasets: [{
            data: [0,0,0]
        }]
    }
});

function updateChart() {
    chart.data.datasets[0].data = [
        stats.ripe,
        stats.unripe,
        stats.overripe
    ];
    chart.update();
}