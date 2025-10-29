const ort = require("onnxruntime-node");
const express = require('express');
const multer = require("multer");
const sharp = require("sharp");
const fs = require("fs");
const ffmpeg = require("fluent-ffmpeg");
const path = require('path');
const crypto = require('crypto');
const cluster = require('cluster');
const os = require('os');
const mysql = require('mysql2/promise');

// MySQL connection pool configuration
const dbConfig = {
    host: 'localhost',
    user: 'root',
    password: 'root',
    database: 'object_detection_db',
    waitForConnections: true,
    connectionLimit: 10,
    queueLimit: 0
};

// Determine number of worker processes
const numCPUs = os.cpus().length;

if (cluster.isMaster) {
    console.log(`Master process ${process.pid} is running`);

    // Initialize database on master process
    initializeDatabase().then(() => {
        console.log('Database initialized successfully');
        
        // Fork workers
        for (let i = 0; i < numCPUs; i++) {
            cluster.fork();
        }

        cluster.on('exit', (worker, code, signal) => {
            console.log(`Worker ${worker.process.pid} died`);
            cluster.fork();
        });
    }).catch(err => {
        console.error('Failed to initialize database:', err);
        process.exit(1);
    });
} else {
    // Worker process code
    const app = express();
    const http = require('http').createServer(app);
    const io = require('socket.io')(http);
    
    app.use(express.static('public'));
    app.use('/captures', express.static('captures'));

    // Create database pool for worker
    const pool = mysql.createPool(dbConfig);

    // Configure multer for video upload
    const storage = multer.diskStorage({
        destination: (req, file, cb) => {
            const uploadDir = path.join(__dirname, 'uploads');
            if (!fs.existsSync(uploadDir)) {
                fs.mkdirSync(uploadDir);
            }
            cb(null, uploadDir);
        },
        filename: (req, file, cb) => {
            const uniqueSuffix = crypto.randomBytes(8).toString('hex');
            cb(null, `${uniqueSuffix}-${file.originalname}`);
        }
    });

    const upload = multer({
        storage: storage,
        limits: {
            fileSize: 80 * 1024 * 1024 // 80MB limit
        }
    });

    // Ensure captures directory exists
    const capturesDir = path.join(__dirname, 'captures');
    if (!fs.existsSync(capturesDir)) {
        fs.mkdirSync(capturesDir);
    }

    // Define YOLOv8 class labels
    const yolo_classes = [
        "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
        "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
        "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
        "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    ];

    // Verify ONNX model exists
    const modelPath = path.join(__dirname, 'yolov8m.onnx');
    if (!fs.existsSync(modelPath)) {
        console.error('ERROR: YOLOv8 model file not found!');
        process.exit(1);
    }

    // Initialize model session at worker startup
    let modelSession;
    (async () => {
        try {
            modelSession = await ort.InferenceSession.create(modelPath);
            console.log(`Worker ${process.pid} initialized model session`);
        } catch (error) {
            console.error('Failed to initialize model:', error);
            process.exit(1);
        }
    })();

    // Socket.io connection handling
    io.on('connection', (socket) => {
        console.log('Client connected:', socket.id);
        
        socket.on('disconnect', () => {
            console.log('Client disconnected:', socket.id);
        });
    });

    app.post('/detect', upload.single('video'), async (req, res) => {
        if (!req.file) {
            return res.status(400).send('No video file uploaded');
        }

        const videoPath = req.file.path;
        const videoId = crypto.randomBytes(16).toString('hex');
        
        console.log('Processing video:', {
            path: videoPath,
            videoId: videoId,
            mimetype: req.file.mimetype,
            size: req.file.size,
            originalName: req.file.originalname
        });

        try {
            const results = await detectObjectsInVideo(videoPath, videoId, req.file.originalname);
            console.log(`Processed ${results.length} frames with detections`);
            
            fs.unlinkSync(videoPath);
            
            res.json(results);
        } catch (error) {
            console.error('Error processing video:', error);
            if (fs.existsSync(videoPath)) {
                fs.unlinkSync(videoPath);
            }
            res.status(500).send(`Error processing video: ${error.message}`);
        }
    });

    // API endpoint to get recent detections
    app.get('/api/detections', async (req, res) => {
        try {
            const limit = parseInt(req.query.limit) || 50;
            const [rows] = await pool.execute(
                'SELECT * FROM detections ORDER BY detected_at DESC LIMIT ?',
                [limit]
            );
            res.json(rows);
        } catch (error) {
            console.error('Error fetching detections:', error);
            res.status(500).json({ error: 'Failed to fetch detections' });
        }
    });

    async function captureAndSaveDetection(frameBuffer, detection, videoId, videoName, frameNumber) {
        const [x1, y1, x2, y2, label, confidence] = detection;
        
        try {
            // Extract the detected object region
            const img = sharp(frameBuffer);
            const metadata = await img.metadata();
            
            // Ensure coordinates are within bounds
            const cropX = Math.max(0, Math.floor(x1));
            const cropY = Math.max(0, Math.floor(y1));
            const cropWidth = Math.min(Math.floor(x2 - x1), metadata.width - cropX);
            const cropHeight = Math.min(Math.floor(y2 - y1), metadata.height - cropY);

            if (cropWidth <= 0 || cropHeight <= 0) {
                console.log('Invalid crop dimensions, skipping');
                return null;
            }

            // Crop and save the detected object
            const captureFilename = `${videoId}_frame${frameNumber}_${label}_${Date.now()}.jpg`;
            const capturePath = path.join(capturesDir, captureFilename);
            
            await img
                .extract({ 
                    left: cropX, 
                    top: cropY, 
                    width: cropWidth, 
                    height: cropHeight 
                })
                .jpeg({ quality: 90 })
                .toFile(capturePath);

            // Save to database
            const [result] = await pool.execute(
                `INSERT INTO detections 
                (video_id, video_name, frame_number, object_class, confidence, 
                 bbox_x1, bbox_y1, bbox_x2, bbox_y2, capture_path) 
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
                [videoId, videoName, frameNumber, label, confidence, x1, y1, x2, y2, captureFilename]
            );

            const detectionData = {
                id: result.insertId,
                video_id: videoId,
                video_name: videoName,
                frame_number: frameNumber,
                object_class: label,
                confidence: confidence,
                capture_path: captureFilename,
                capture_url: `/captures/${captureFilename}`,
                detected_at: new Date()
            };

            // Emit real-time notification to all connected clients
            io.emit('new_detection', detectionData);

            console.log(`Captured ${label} from frame ${frameNumber}`);
            return detectionData;
        } catch (error) {
            console.error('Error capturing detection:', error);
            return null;
        }
    }

    function cleanupTempDir(tempDir) {
        if (fs.existsSync(tempDir)) {
            fs.rmSync(tempDir, { recursive: true });
            console.log('Temporary directory cleaned up:', tempDir);
        }
    }

    async function detectObjectsInVideo(videoPath, videoId, videoName) {
        return new Promise((resolve, reject) => {
            const tempDir = path.join(__dirname, `temp_frames_${process.pid}_${Date.now()}`);
            
            if (fs.existsSync(tempDir)) {
                fs.rmSync(tempDir, { recursive: true });
            }
            fs.mkdirSync(tempDir);
            
            console.log('Starting video processing...');
            
            ffmpeg(videoPath)
                .outputOptions([
                    '-vf', 'fps=1',
                    '-vsync', '0',
                    '-frame_pts', '1'
                ])
                .output(path.join(tempDir, 'frame-%d.jpg'))
                .on('start', () => console.log('FFmpeg started processing'))
                .on('progress', (progress) => {
                    console.log(`FFmpeg Progress: ${progress.percent}%`);
                })
                .on('error', (err) => {
                    console.error('FFmpeg error:', err);
                    cleanupTempDir(tempDir);
                    reject(err);
                })
                .on('end', async () => {
                    try {
                        console.log('FFmpeg finished extracting frames');
                        const frameFiles = fs.readdirSync(tempDir)
                            .filter(file => file.endsWith('.jpg'))
                            .sort((a, b) => {
                                const numA = parseInt(a.match(/\d+/)[0]);
                                const numB = parseInt(b.match(/\d+/)[0]);
                                return numA - numB;
                            });
                        
                        console.log(`Found ${frameFiles.length} frames to process`);
                        
                        const batchSize = 4;
                        const results = new Array(frameFiles.length);
                        
                        for (let i = 0; i < frameFiles.length; i += batchSize) {
                            const batch = frameFiles.slice(i, i + batchSize);
                            const batchPromises = batch.map(async (file, batchIndex) => {
                                const frameNumber = i + batchIndex;
                                const frameBuffer = fs.readFileSync(path.join(tempDir, file));
                                const detections = await detectObjectsOnImage(frameBuffer);
                                results[frameNumber] = detections;
                                
                                // Capture and save each detection
                                for (const detection of detections) {
                                    await captureAndSaveDetection(
                                        frameBuffer, 
                                        detection, 
                                        videoId, 
                                        videoName, 
                                        frameNumber
                                    );
                                }
                                
                                console.log(`Processed frame ${file}: found ${detections.length} objects`);
                            });
                            
                            await Promise.all(batchPromises);
                        }
                        
                        cleanupTempDir(tempDir);
                        resolve(results);
                    } catch (err) {
                        console.error('Frame processing error:', err);
                        cleanupTempDir(tempDir);
                        reject(err);
                    }
                })
                .run();
        });
    }

    async function detectObjectsOnImage(imageBuffer) {
        try {
            const img = sharp(imageBuffer);
            const metadata = await img.metadata();
            
            if (!metadata || !metadata.width || !metadata.height) {
                throw new Error('Invalid image metadata');
            }

            const processedBuffer = await img.jpeg().toBuffer();
            const [input, imgWidth, imgHeight] = await prepareInput(processedBuffer);
            const output = await runModel(input);
            const detections = processOutput(output, imgWidth, imgHeight);
            
            return detections;
        } catch (error) {
            console.error('Error in object detection:', error);
            return [];
        }
    }

    async function runModel(input) {
        if (!modelSession) {
            throw new Error('Model session not initialized');
        }

        try {
            const tensor = new ort.Tensor('float32', input, [1, 3, 640, 640]);
            const results = await modelSession.run({ images: tensor });
            
            if (!results['output0'] || !results['output0'].data) {
                throw new Error('Model output is invalid');
            }
            
            return results['output0'].data;
        } catch (error) {
            console.error('Error running model:', error);
            throw error;
        }
    }

    async function prepareInput(imageBuffer) {
        try {
            const img = sharp(imageBuffer);
            const metadata = await img.metadata();
            
            if (!metadata || !metadata.width || !metadata.height) {
                throw new Error('Invalid image metadata');
            }
            
            const [imgWidth, imgHeight] = [metadata.width, metadata.height];
            
            const resizedImage = await img
                .removeAlpha()
                .resize(640, 640, {
                    fit: 'fill',
                    withoutEnlargement: false
                })
                .raw()
                .toBuffer({ resolveWithObject: true });

            if (resizedImage.data.length !== 640 * 640 * 3) {
                throw new Error(`Invalid image dimensions: ${resizedImage.data.length} bytes`);
            }

            const channels = {
                r: new Float32Array(640 * 640),
                g: new Float32Array(640 * 640),
                b: new Float32Array(640 * 640)
            };

            for (let i = 0; i < resizedImage.data.length; i += 3) {
                const pixel = i / 3;
                channels.r[pixel] = resizedImage.data[i] / 255.0;
                channels.g[pixel] = resizedImage.data[i + 1] / 255.0;
                channels.b[pixel] = resizedImage.data[i + 2] / 255.0;
            }

            const input = new Float32Array([...channels.r, ...channels.g, ...channels.b]);
            return [input, imgWidth, imgHeight];
        } catch (error) {
            console.error('Error in prepareInput:', error);
            throw error;
        }
    }

    function processOutput(output, imgWidth, imgHeight) {
        let processedBoxes = [];
        const confidenceThreshold = 0.5;
        const numClasses = 80;
        const numBoxes = 8400;

        for (let i = 0; i < numBoxes; i++) {
            let maxConfidence = 0;
            let detectedClass = -1;

            for (let j = 0; j < numClasses; j++) {
                const confidence = output[numBoxes * (j + 4) + i];
                if (confidence > maxConfidence) {
                    maxConfidence = confidence;
                    detectedClass = j;
                }
            }

            if (maxConfidence < confidenceThreshold) continue;

            const x = output[i];
            const y = output[numBoxes + i];
            const w = output[2 * numBoxes + i];
            const h = output[3 * numBoxes + i];

            const x1 = Math.max(0, ((x - w/2) / 640) * imgWidth);
            const y1 = Math.max(0, ((y - h/2) / 640) * imgHeight);
            const x2 = Math.min(imgWidth, ((x + w/2) / 640) * imgWidth);
            const y2 = Math.min(imgHeight, ((y + h/2) / 640) * imgHeight);

            processedBoxes.push([x1, y1, x2, y2, yolo_classes[detectedClass], maxConfidence]);
        }

        processedBoxes.sort((a, b) => b[5] - a[5]);

        const selectedBoxes = [];
        const iouThreshold = 0.7;

        while (processedBoxes.length > 0) {
            selectedBoxes.push(processedBoxes[0]);
            processedBoxes = processedBoxes.slice(1).filter(box => 
                calculateIOU(processedBoxes[0], box) < iouThreshold
            );
        }

        return selectedBoxes;
    }

    function calculateIOU(box1, box2) {
        const [x1_1, y1_1, x2_1, y2_1] = box1;
        const [x1_2, y1_2, x2_2, y2_2] = box2;

        const intersectionX1 = Math.max(x1_1, x1_2);
        const intersectionY1 = Math.max(y1_1, y1_2);
        const intersectionX2 = Math.min(x2_1, x2_2);
        const intersectionY2 = Math.min(y2_1, y2_2);

        const intersectionArea = Math.max(0, intersectionX2 - intersectionX1) * 
                               Math.max(0, intersectionY2 - intersectionY1);

        const box1Area = (x2_1 - x1_1) * (y2_1 - y1_1);
        const box2Area = (x2_2 - x1_2) * (y2_2 - y1_2);
        const unionArea = box1Area + box2Area - intersectionArea;

        return intersectionArea / unionArea;
    }

    const PORT = process.env.PORT || 3000;
    http.listen(PORT, () => {
        console.log(`Worker ${process.pid} listening on port ${PORT}`);
    });
}

// Database initialization function (runs on master process)

async function initializeDatabase() {
    const connection = await mysql.createConnection({
        host: dbConfig.host,
        user: dbConfig.user,
        password: dbConfig.password
    });

    // Use query() instead of execute() for commands that don't support prepared statements
    await connection.query(`CREATE DATABASE IF NOT EXISTS ${dbConfig.database}`);
    await connection.query(`USE ${dbConfig.database}`);
    await connection.query(`
        CREATE TABLE IF NOT EXISTS detections (
            id INT AUTO_INCREMENT PRIMARY KEY,
            video_id VARCHAR(255) NOT NULL,
            video_name VARCHAR(255) NOT NULL,
            frame_number INT NOT NULL,
            object_class VARCHAR(50) NOT NULL,
            confidence FLOAT NOT NULL,
            bbox_x1 FLOAT NOT NULL,
            bbox_y1 FLOAT NOT NULL,
            bbox_x2 FLOAT NOT NULL,
            bbox_y2 FLOAT NOT NULL,
            capture_path VARCHAR(255) NOT NULL,
            detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_video_id (video_id),
            INDEX idx_object_class (object_class),
            INDEX idx_detected_at (detected_at)
        )
    `);

    await connection.end();
    console.log('Database tables created successfully');
}