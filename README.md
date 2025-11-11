## User Guide

### 1. Setup
Requirements:
 Python 3.10+ and optionally an NVIDIA GPU for better performance.

Install all required packages:
~~~bash
pip install -r requirements.txt
~~~

There are multiple requirements.txt. One for each: card_classification/, card_detection/, main_pipeline/.
If one wants to only test the pipeline for example then go into the main_pipeline directory and install those requirements.
This way only the right packages get installed.

### 2. Structure
- card_classification: Contains the code to train and test the classification models.
- card_detection: Contains the code to train and test the detection models.
- main_pipeline: Contains the code for the pipeline. It is self-contained and ready to be run.

### 3. Import Large Files
Since some files life the video footage and faiss index were quite large they must be added separately.

The following files must be added for the main pipeline to work:

- The contents of the 'testing_footage/' folder must be moved to 'testing_footage/'.
- The contents of the 'FAISS_index/' folder must be moved to 'main_pipeline/FAISS_index/' for DINOv2 to work.
- To test BEiT the contents of the 'beit_checkpoints/' folder must be moved to 'main_pipeline/beit_checkpoints'. 

Since the BEiT Checkpoints are very large folders they are optional for the system to work.
The system will work with only DINOv2 installed.

The YOLO weights for YOLOv8l-OBB are already in the correct folder.
For testing the YOLOv11n-OBB model provided in the external folder, replace the 'main_pipeline/yolo_weights/best.pt'.


### 4. Run the Pipeline

#### Video Input
~~~bash
python main.py --video path/to/gameplay.mp4
~~~

#### Webcam usage
~~~bash
python main.py --camera 0
~~~

#### Image Input
~~~bash
python main.py --image path/to/image.jpg --image-output result.jpg
~~~

### 4.1. Useful Options
| Option | Description | Example |
|--------|-------------|---------|
| `--frame-skip` | Process every n-th frame | `--frame-skip 30` |
| `--yolo-confidence` | Minimum detection confidence | `--yolo-confidence 0.6` |
| `--enable-game-state` | Enable card count + game state tracking | `--enable-game-state` |
| `--game-state-log-interval` | Time interval in seconds between game state updates | `--game-state-log-interval 5.0` |
| `--field-split-ratio` | Adjusts field division (0.5 is middle of frame) | `--field-split-ratio 0.52` |
| `--show-exclusion-areas` | Visually highlight ignored areas. For example player hands | `--show-exclusion-areas` |
| `--disable-exclusion` | Disable exclusion zones | `--disable-exclusion` |
| `--image` | Process image instead of a video | `--image path/to/image.jpg` |
| `--image-output` | Save annotated image | `--image-output result.jpg` |
| `--save-output` | Save annotated video output | `--save-output --output-path result.mp4` |

**Example:**
~~~bash
python main.py --video gameplay.mp4 --enable-game-state --game-state-log-interval 3.0 --show-exclusion-areas --save-output
~~~


### 4.2. Controls for Video
- **SPACE or P:** Pause or resume video  
- **Close Window:** Stop processing  

### 4.3. Concrete examples to execute with test images and video
~~~bash
python main.py --image ../testing_footage/testing_footage_01_frame_2.png

python main.py --image ../testing_footage/testing_footage_01_frame_2.png --classifier beit-base

python main.py --video ../testing_footage/gameplay_7_cut.mp4

python main.py --video ../testing_footage/gameplay_7_cut.mp4 --classifier beit-base
~~~


The following prompt in combination with Claude Sonnet 4.1 was used to make the code and its output more readable. The output was then always checked again by me:

~~~
Go through the provided code and improve it by adding comments, logging, and error checking where appropriate.

Follow these guidelines:

Comments:

Add concise comments to clarify important sections or logic, not every line.

Use simple, direct phrasing that describes the purpose of the code block.

Add section headers for major parts of the file (e.g., “# Data loading”, “# Model initialization”, “# Evaluation”).

Keep comments consistent and readable.

Logging:

Add lightweight logging for key operations (starting, completing, or failing important tasks).

Use short, clear messages such as “Loading data...”, “Model trained.”, or “Error reading file.”

Avoid unnecessary or repetitive logs.

Error Checking:

Add minimal and practical error handling where failures are likely or easy to check (e.g., file access, user input).

Keep error checks simple and unobtrusive.

Use short, informative error messages.

General Rules:

You are allowed to move code around but do not overcomplicate the code.

Maintain the existing functionality and structure.

Ensure consistent formatting and indentation.

Return only the improved code with the new comments, logging, and error handling included — no explanations or summaries.
~~~