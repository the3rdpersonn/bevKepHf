function results = allInOneHomeworkPipeline()
%ALLINONEHOMEWORKPIPELINE One-file MATLAB pipeline for the pig homework.
%
% This file intentionally contains the main script and the helper functions
% in one place, so it can be sent to a classmate without the whole project.
%
% HOW TO RUN:
%   1. Put this file anywhere inside your project folder, or set projectRoot
%      below manually.
%   2. Edit the "MODOSITANDO BEALLITASOK" block.
%   3. Run:
%          results = allInOneHomeworkPipeline();
%
% Required MATLAB products depend on the selected steps:
%   - Computer Vision Toolbox / Deep Learning Toolbox
%   - SOLOv2 and HRNet support available in your MATLAB installation

%% ===================== MODOSITANDO BEALLITASOK ==========================
% These are the main paths your classmate must change.

% MODOSITANDO: project root. Usually this auto-detects the parent folder of
% the "matlab" folder. If the script is elsewhere, replace this with an
% absolute path, e.g. "D:\uni\s8\kepfeldolgozas\HF".
projectRoot = fileparts(fileparts(mfilename("fullpath")));

% MODOSITANDO: CVAT YOLO export folders.
% Segmentation export must contain "images" and "labels" subfolders.
segmentationDatasetRoot = fullfile(projectRoot, "cvat_exports", "1157 dataset");

% Pose export must contain "images" and "labels" subfolders.
poseDatasetRoot = fullfile(projectRoot, "cvat_exports", "1257 dataset");

% MODOSITANDO: output folder. Models, figures, splits, and pose crops are
% saved here. Change this if you do not want to overwrite old outputs.
outputRoot = fullfile(projectRoot, "outputs_single_file");

% MODOSITANDO: run switches. Keep prepareData=true at least once.
prepareData = defaultFlag(true);
trainSOLOv2Model = defaultFlag(true);
trainHRNetModel = defaultFlag(true);

% MODOSITANDO: training parameters. Increase epochs if there is time.
trainFraction = 0.80;
randomSeed = 7;
soloEpochs = 5;
hrnetEpochs = 15;
miniBatchSegmentation = 1;
miniBatchPose = 2;

% MODOSITANDO: class ids from the CVAT YOLO segmentation export.
% In our export: 0 = pig, 6 = pig_part.
segmentationClassIds = [0 6];
segmentationClassNames = ["pig", "pig_part"];

% MODOSITANDO: pose keypoints and skeleton edges. Change only if the task
% document uses different body parts or a different ordering.
keypointNames = ["Nose","Head","LShoulder","RShoulder","LPaw","RPaw", ...
    "Torso","LHip","RHip","Tail","LFoot","RFoot"];
keypointConnections = [1 2; 2 3; 2 4; 3 4; 3 7; 4 7; ...
    7 8; 7 9; 8 9; 8 11; 9 12; 9 10];

% MODOSITANDO: image sizes used by the models.
soloInputSize = [320 320 3];
poseCropSize = [256 256];
poseCropPadding = 1.30;

%% ===================== PIPELINE START ===================================
rng(randomSeed);

modelRoot = fullfile(outputRoot, "models");
figureRoot = fullfile(outputRoot, "figures");
splitRoot = fullfile(outputRoot, "splits");
poseCropRoot = fullfile(outputRoot, "pose_crops");
ensureDir(outputRoot);
ensureDir(modelRoot);
ensureDir(figureRoot);
ensureDir(splitRoot);
ensureDir(poseCropRoot);

env = executionEnvironment();
fprintf("Execution environment: %s\n", env);

results = struct();
results.startedAt = datetime("now");
results.executionEnvironment = env;

if prepareData
    fprintf("Preparing datasets...\n");
    [segPairs, poseCropTable, segTrainIdx, segTestIdx, poseTrainIdx, poseTestIdx] = ...
        prepareDatasets(segmentationDatasetRoot, poseDatasetRoot, outputRoot, ...
        splitRoot, poseCropRoot, trainFraction, poseCropPadding, poseCropSize, ...
        segmentationClassIds, segmentationClassNames, keypointNames);
else
    fprintf("Loading existing prepared datasets...\n");
    segPairs = makeYoloPairs(segmentationDatasetRoot);
    load(fullfile(splitRoot, "segmentation_split.mat"), "segTrainIdx", "segTestIdx");
    load(fullfile(poseCropRoot, "pose_annotations.mat"), "poseCropTable");
    load(fullfile(splitRoot, "pose_crop_split.mat"), "poseTrainIdx", "poseTestIdx");
end

if trainSOLOv2Model
    fprintf("Training SOLOv2...\n");
    results.segmentation = trainSegmentationModel(segPairs, segTrainIdx, segTestIdx, ...
        modelRoot, figureRoot, env, soloEpochs, miniBatchSegmentation, ...
        soloInputSize, segmentationClassIds, segmentationClassNames);
end

if trainHRNetModel
    fprintf("Training HRNet...\n");
    results.pose = trainPoseModel(poseCropTable, poseTrainIdx, poseTestIdx, ...
        modelRoot, figureRoot, env, hrnetEpochs, miniBatchPose, poseCropSize, ...
        keypointNames, keypointConnections);
end

results.finishedAt = datetime("now");
save(fullfile(outputRoot, "all_in_one_results.mat"), "results");
fprintf("Done. Outputs saved to:\n%s\n", outputRoot);
end

%% ===================== DATA PREPARATION =================================
function [segPairs, poseCropTable, segTrainIdx, segTestIdx, poseTrainIdx, poseTestIdx] = ...
    prepareDatasets(segRoot, poseRoot, outputRoot, splitRoot, poseCropRoot, ...
    trainFraction, poseCropPadding, poseCropSize, classIds, classNames, keypointNames)

segPairs = makeYoloPairs(segRoot);
posePairs = makeYoloPairs(poseRoot);

if any(~segPairs.hasLabel)
    error("Some segmentation images do not have matching label files.");
end
if any(~posePairs.hasLabel)
    error("Some pose images do not have matching label files.");
end

validateSegmentationPairs(segPairs, classIds, classNames);
validatePosePairs(posePairs, keypointNames);

[segTrainIdx, segTestIdx] = splitIndices(height(segPairs), trainFraction);
save(fullfile(splitRoot, "segmentation_split.mat"), "segTrainIdx", "segTestIdx");

poseCropTable = createPoseCrops(posePairs, poseCropRoot, poseCropPadding, poseCropSize, keypointNames);
[poseTrainIdx, poseTestIdx] = splitIndices(height(poseCropTable), trainFraction);
save(fullfile(splitRoot, "pose_crop_split.mat"), "poseTrainIdx", "poseTestIdx");
save(fullfile(poseCropRoot, "pose_annotations.mat"), "poseCropTable");

previewSegmentationSamples(segPairs, fullfile(outputRoot, "figures", "segmentation_preview.png"), ...
    classIds, classNames, 6);
previewPoseSamples(poseCropTable, fullfile(outputRoot, "figures", "pose_crop_preview.png"), 12);
end

function pairs = makeYoloPairs(datasetRoot)
imageRoot = fullfile(datasetRoot, "images");
labelRoot = fullfile(datasetRoot, "labels");
if ~isfolder(imageRoot) || ~isfolder(labelRoot)
    error("Dataset root must contain images and labels folders: %s", datasetRoot);
end

imageDs = imageDatastore(imageRoot, IncludeSubfolders=true, ...
    FileExtensions=[".jpg", ".jpeg", ".png"]);
imageFiles = string(imageDs.Files);
labelFiles = strings(numel(imageFiles), 1);
hasLabel = false(numel(imageFiles), 1);

for i = 1:numel(imageFiles)
    rel = erase(imageFiles(i), string(imageRoot) + filesep);
    [relDir, stem] = fileparts(rel);
    candidate = fullfile(labelRoot, relDir, stem + ".txt");
    labelFiles(i) = candidate;
    hasLabel(i) = isfile(candidate);
end

pairs = table(imageFiles(:), labelFiles(:), hasLabel(:), ...
    VariableNames={'imageFilename', 'labelFilename', 'hasLabel'});
pairs = sortrows(pairs, "imageFilename");
end

function [trainIdx, testIdx] = splitIndices(n, trainFraction)
order = randperm(n);
nTrain = floor(n * trainFraction);
trainIdx = sort(order(1:nTrain));
testIdx = sort(order(nTrain + 1:end));
end

%% ===================== TRAINING =========================================
function result = trainSegmentationModel(segPairs, trainIdx, testIdx, modelRoot, ...
    figureRoot, env, epochs, miniBatchSize, inputSize, classIds, classNames)

result = struct("ok", false, "message", "", "epochs", epochs);
try
    trainDs = createSegmentationDatastore(segPairs, trainIdx, classIds, classNames);
    valDs = createSegmentationDatastore(segPairs, testIdx, classIds, classNames);

    detector = solov2("light-resnet18-coco", classNames, InputSize=inputSize);
    options = trainingOptions("sgdm", ...
        MaxEpochs=epochs, ...
        MiniBatchSize=miniBatchSize, ...
        InitialLearnRate=1e-4, ...
        Shuffle="every-epoch", ...
        ValidationData=valDs, ...
        ValidationFrequency=max(10, floor(numel(trainIdx)/4)), ...
        VerboseFrequency=max(10, floor(numel(trainIdx)/4)), ...
        ExecutionEnvironment=env, ...
        Plots="none");

    [trainedDetector, info] = trainSOLOV2(trainDs, detector, options, ...
        FreezeSubNetwork="backboneAndNeck");

    result.modelFile = fullfile(modelRoot, "soloV2_detector.mat");
    result.infoFile = fullfile(modelRoot, "soloV2_info.mat");
    result.curveFile = fullfile(figureRoot, "soloV2_training_curve.png");
    result.previewFile = fullfile(figureRoot, "soloV2_prediction_preview.png");
    save(result.modelFile, "trainedDetector", "-v7.3");
    save(result.infoFile, "info");
    saveTrainingCurve(info, result.curveFile, "SOLOv2 training loss");
    saveSegmentationPredictionPreview(trainedDetector, segPairs, testIdx, ...
        result.previewFile, env);
    result.ok = true;
    result.message = "SOLOv2 training completed.";
catch err
    result.message = string(getReport(err, "extended", "hyperlinks", "off"));
end
disp(result);
end

function result = trainPoseModel(poseCropTable, trainIdx, testIdx, modelRoot, ...
    figureRoot, env, epochs, miniBatchSize, cropSize, keypointNames, connections)

result = struct("ok", false, "message", "", "epochs", epochs);
try
    trainDs = createPoseDatastore(poseCropTable, trainIdx);
    valDs = createPoseDatastore(poseCropTable, testIdx);

    detector = hrnetObjectKeypointDetector("human-full-body-w32", keypointNames, ...
        InputSize=[cropSize 3], KeypointConnections=connections);

    options = trainingOptions("adam", ...
        MaxEpochs=epochs, ...
        MiniBatchSize=miniBatchSize, ...
        InitialLearnRate=1e-4, ...
        Shuffle="every-epoch", ...
        ValidationData=valDs, ...
        ValidationFrequency=max(3, floor(numel(trainIdx)/miniBatchSize)), ...
        VerboseFrequency=max(3, floor(numel(trainIdx)/miniBatchSize)), ...
        ExecutionEnvironment=env, ...
        Plots="none");

    [trainedKeypointDetector, info] = trainHRNetObjectKeypointDetector(trainDs, detector, options);

    result.modelFile = fullfile(modelRoot, "hrnet_detector.mat");
    result.infoFile = fullfile(modelRoot, "hrnet_info.mat");
    result.curveFile = fullfile(figureRoot, "hrnet_training_curve.png");
    result.previewFile = fullfile(figureRoot, "hrnet_prediction_preview.png");
    save(result.modelFile, "trainedKeypointDetector", "-v7.3");
    save(result.infoFile, "info");
    saveTrainingCurve(info, result.curveFile, "HRNet training loss");
    savePosePredictionPreview(trainedKeypointDetector, poseCropTable, testIdx, ...
        connections, result.previewFile, env);
    result.ok = true;
    result.message = "HRNet training completed.";
catch err
    result.message = string(getReport(err, "extended", "hyperlinks", "off"));
end
disp(result);
end

%% ===================== DATASTORES =======================================
function ds = createSegmentationDatastore(pairs, indices, classIds, classNames)
subset = pairs(indices, :);
ds = fileDatastore(cellstr(subset.imageFilename), ...
    ReadFcn=@(imageFile) readSegmentationSample(imageFile, subset, classIds, classNames), ...
    FileExtensions=[".jpg", ".jpeg", ".png"]);
end

function data = readSegmentationSample(imageFile, subset, classIds, classNames)
idx = find(subset.imageFilename == string(imageFile), 1);
image = imread(imageFile);
info = imfinfo(imageFile);
[boxes, labels, masks] = readYoloSegmentationLabel(subset.labelFilename(idx), ...
    [info.Height info.Width], classIds, classNames);
data = {image, boxes, labels, masks};
end

function ds = createPoseDatastore(poseTable, indices)
subset = poseTable(indices, :);
ds = fileDatastore(cellstr(subset.imageFilename), ...
    ReadFcn=@(imageFile) readPoseSample(imageFile, subset), ...
    FileExtensions=".png");
end

function data = readPoseSample(imageFile, subset)
idx = find(subset.imageFilename == string(imageFile), 1);
image = imread(imageFile);
points = single(subset.keypoints{idx});
visibility = single(subset.visibility{idx} == 2);
keypoints = table({[points visibility]}, VariableNames="keypoints");
bbox = round(subset.bbox(idx, :));
data = {image, keypoints, bbox, categorical("pig")};
end

%% ===================== YOLO PARSERS =====================================
function [boxes, labels, masks, polygons] = readYoloSegmentationLabel(labelFile, imageSize, classIds, classNames)
if numel(classIds) ~= numel(classNames)
    error("classIds and classNames must have the same length.");
end
classKeys = num2cell(classIds);
classValues = cellstr(classNames);
for k = 1:numel(classValues)
    classValues{k} = categorical(string(classValues{k}), classNames);
end
classMap = containers.Map(classKeys, classValues);
rows = imageSize(1);
cols = imageSize(2);
lines = readNonEmptyLines(labelFile);

boxes = zeros(0, 4);
labels = categorical(strings(0, 1), classNames);
masks = false(rows, cols, 0);
polygons = cell(0, 1);

for i = 1:numel(lines)
    values = sscanf(lines(i), "%f").';
    if numel(values) < 7 || mod(numel(values) - 1, 2) ~= 0
        error("Invalid segmentation row in %s line %d.", labelFile, i);
    end
    classId = values(1);
    if ~isKey(classMap, classId)
        error("Unexpected segmentation class %g in %s line %d.", classId, labelFile, i);
    end
    coords = reshape(values(2:end), 2, []).';
    x = clamp(coords(:, 1) * cols, 1, cols);
    y = clamp(coords(:, 2) * rows, 1, rows);
    mask = poly2mask(x, y, rows, cols);
    xmin = min(x);
    ymin = min(y);
    xmax = max(x);
    ymax = max(y);

    boxes(end + 1, :) = [xmin, ymin, max(1, xmax - xmin), max(1, ymax - ymin)]; %#ok<AGROW>
    labels(end + 1, 1) = classMap(classId); %#ok<AGROW>
    masks(:, :, end + 1) = mask; %#ok<AGROW>
    polygons{end + 1, 1} = [x, y]; %#ok<AGROW>
end
end

function annotations = readYoloPoseLabel(labelFile, imageSize, keypointNames)
rows = imageSize(1);
cols = imageSize(2);
lines = readNonEmptyLines(labelFile);
numKeypoints = numel(keypointNames);
expectedLength = 5 + 3 * numKeypoints;

annotations = struct("classId", {}, "bbox", {}, "keypoints", {}, ...
    "visibility", {}, "keypointNames", {});

for i = 1:numel(lines)
    values = sscanf(lines(i), "%f").';
    if numel(values) ~= expectedLength
        error("Invalid pose row length %d in %s line %d.", numel(values), labelFile, i);
    end
    if values(1) ~= 0
        error("Unexpected pose class %g in %s line %d.", values(1), labelFile, i);
    end

    cx = values(2) * cols;
    cy = values(3) * rows;
    bw = values(4) * cols;
    bh = values(5) * rows;
    bbox = [cx - bw / 2, cy - bh / 2, bw, bh];

    kpValues = reshape(values(6:end), 3, []).';
    keypoints = [kpValues(:, 1) * cols, kpValues(:, 2) * rows];
    visibility = kpValues(:, 3);

    annotations(end + 1) = struct("classId", 0, "bbox", bbox, ...
        "keypoints", keypoints, "visibility", visibility, ...
        "keypointNames", keypointNames); %#ok<AGROW>
end
end

function lines = readNonEmptyLines(fileName)
if ~isfile(fileName)
    lines = strings(0, 1);
    return;
end
content = string(splitlines(fileread(fileName)));
lines = strtrim(content);
lines = lines(lines ~= "");
end

%% ===================== POSE CROPS =======================================
function cropTable = createPoseCrops(pairs, outputRoot, paddingScale, outputSize, keypointNames)
imageOutDir = fullfile(outputRoot, "images");
ensureDir(imageOutDir);

imageFilename = strings(0, 1);
sourceImage = strings(0, 1);
sourceLabel = strings(0, 1);
sourceRow = zeros(0, 1);
bbox = zeros(0, 4);
keypoints = cell(0, 1);
visibility = cell(0, 1);

cropId = 0;
for i = 1:height(pairs)
    image = imread(pairs.imageFilename(i));
    info = imfinfo(pairs.imageFilename(i));
    anns = readYoloPoseLabel(pairs.labelFilename(i), [info.Height info.Width], keypointNames);

    for j = 1:numel(anns)
        cropId = cropId + 1;
        [cropImage, localBox, localKeypoints] = cropOnePose(image, anns(j), paddingScale, outputSize);
        cropPath = fullfile(imageOutDir, sprintf("pose_crop_%03d.png", cropId));
        imwrite(cropImage, cropPath);

        imageFilename(end + 1, 1) = string(cropPath); %#ok<AGROW>
        sourceImage(end + 1, 1) = pairs.imageFilename(i); %#ok<AGROW>
        sourceLabel(end + 1, 1) = pairs.labelFilename(i); %#ok<AGROW>
        sourceRow(end + 1, 1) = j; %#ok<AGROW>
        bbox(end + 1, :) = localBox; %#ok<AGROW>
        keypoints{end + 1, 1} = localKeypoints; %#ok<AGROW>
        visibility{end + 1, 1} = anns(j).visibility; %#ok<AGROW>
    end
end

cropTable = table(imageFilename, sourceImage, sourceLabel, sourceRow, bbox, keypoints, visibility, ...
    VariableNames={'imageFilename', 'sourceImage', 'sourceLabel', 'sourceRow', ...
    'bbox', 'keypoints', 'visibility'});
end

function [cropImage, localBox, localKeypoints] = cropOnePose(image, ann, paddingScale, outputSize)
[rows, cols, ~] = size(image);
box = ann.bbox;
cx = box(1) + box(3) / 2;
cy = box(2) + box(4) / 2;
side = max(box(3), box(4)) * paddingScale;
x1 = max(1, floor(cx - side / 2));
y1 = max(1, floor(cy - side / 2));
x2 = min(cols, ceil(cx + side / 2));
y2 = min(rows, ceil(cy + side / 2));

crop = image(y1:y2, x1:x2, :);
scaleX = outputSize(2) / size(crop, 2);
scaleY = outputSize(1) / size(crop, 1);
cropImage = imresize(crop, outputSize);

localKeypoints = ann.keypoints;
localKeypoints(:, 1) = (localKeypoints(:, 1) - x1 + 1) * scaleX;
localKeypoints(:, 2) = (localKeypoints(:, 2) - y1 + 1) * scaleY;
localBox = [(box(1) - x1 + 1) * scaleX, (box(2) - y1 + 1) * scaleY, ...
    box(3) * scaleX, box(4) * scaleY];
end

%% ===================== PREVIEWS AND CURVES ==============================
function saveTrainingCurve(info, outputFile, plotTitle)
[trainLoss, valLoss] = extractLosses(info);
fig = figure(Visible="off", Color="white");
plot(trainLoss, "-", LineWidth=1.3);
hold on;
if ~isempty(valLoss)
    plot(valLoss, "-", LineWidth=1.3);
    legend(["tanitasi veszteseg", "validacios veszteseg"], Location="northeast");
else
    legend("tanitasi veszteseg", Location="northeast");
end
grid on;
xlabel("iteracio");
ylabel("veszteseg");
title(plotTitle);
exportgraphics(fig, outputFile, Resolution=160);
close(fig);
end

function [trainLoss, valLoss] = extractLosses(info)
if isstruct(info) && isscalar(info)
    trainLoss = double(info.TrainingLoss(:));
    if isfield(info, "ValidationLoss")
        valLoss = double(info.ValidationLoss(:));
    else
        valLoss = [];
    end
else
    trainLoss = double([info.TrainingLoss]');
    if isfield(info, "ValidationLoss")
        valLoss = double([info.ValidationLoss]');
        valLoss = valLoss(~isnan(valLoss));
    else
        valLoss = [];
    end
end
end

function saveSegmentationPredictionPreview(detector, segPairs, testIdx, outputFile, env)
sampleIdx = testIdx(1:min(4, numel(testIdx)));
fig = figure(Visible="off", Position=[100 100 1200 900], Color="white");
tiledlayout(2, 2, Padding="compact", TileSpacing="compact");
for k = 1:numel(sampleIdx)
    image = imread(segPairs.imageFilename(sampleIdx(k)));
    [masks, labels, scores] = segmentObjects(detector, image, Threshold=0.2, ...
        ExecutionEnvironment=env, Acceleration="none");
    overlay = image;
    if ~isempty(masks)
        overlay = insertObjectMask(overlay, masks);
        boxes = masksToBoxes(masks);
        textLabels = string(labels) + " " + compose("%.2f", scores);
        overlay = insertObjectAnnotation(overlay, "rectangle", boxes, cellstr(textLabels), FontSize=12);
    end
    nexttile;
    imshow(overlay);
    title("SOLOv2 predikcio");
end
exportgraphics(fig, outputFile, Resolution=160);
close(fig);
end

function savePosePredictionPreview(detector, poseCropTable, testIdx, connections, outputFile, env)
sampleIdx = testIdx(1:min(6, numel(testIdx)));
fig = figure(Visible="off", Position=[100 100 1200 800], Color="white");
tiledlayout(2, 3, Padding="compact", TileSpacing="compact");
for k = 1:numel(sampleIdx)
    rowIdx = sampleIdx(k);
    image = imread(poseCropTable.imageFilename(rowIdx));
    bbox = [1 1 size(image, 2) size(image, 1)];
    [keypoints, ~, valid] = detect(detector, image, bbox, ExecutionEnvironment=env, Acceleration="none");
    overlay = insertPoseOverlay(image, keypoints(:, :, 1), valid(:, 1), connections);
    nexttile;
    imshow(overlay);
    title("HRNet predikcio");
end
exportgraphics(fig, outputFile, Resolution=160);
close(fig);
end

function previewSegmentationSamples(pairs, outputFile, classIds, classNames, maxSamples)
sampleIdx = round(linspace(1, height(pairs), min(maxSamples, height(pairs))));
tiles = cell(numel(sampleIdx), 1);
for k = 1:numel(sampleIdx)
    idx = sampleIdx(k);
    image = imread(pairs.imageFilename(idx));
    info = imfinfo(pairs.imageFilename(idx));
    [boxes, labels, masks] = readYoloSegmentationLabel(pairs.labelFilename(idx), ...
        [info.Height info.Width], classIds, classNames);
    overlay = image;
    for j = 1:size(masks, 3)
        overlay = labeloverlay(overlay, masks(:, :, j), Transparency=0.70);
    end
    if ~isempty(boxes)
        overlay = insertObjectAnnotation(overlay, "rectangle", boxes, cellstr(string(labels)), ...
            LineWidth=3, FontSize=18);
    end
    overlay = insertText(overlay, [10 10], sprintf("seg %02d", idx), BoxOpacity=0.6, FontSize=20);
    tiles{k} = imresize(overlay, [360 NaN]);
end
sheet = makeContactSheet(tiles, 3, [360 480]);
imwrite(sheet, outputFile);
end

function previewPoseSamples(poseTable, outputFile, maxSamples)
sampleIdx = round(linspace(1, height(poseTable), min(maxSamples, height(poseTable))));
tiles = cell(numel(sampleIdx), 1);
connections = [1 2; 2 3; 2 4; 3 4; 3 7; 4 7; 7 8; 7 9; 8 9; 8 11; 9 12; 9 10];
for k = 1:numel(sampleIdx)
    idx = sampleIdx(k);
    image = imread(poseTable.imageFilename(idx));
    points = poseTable.keypoints{idx};
    overlay = image;
    for c = 1:size(connections, 1)
        p1 = points(connections(c, 1), :);
        p2 = points(connections(c, 2), :);
        overlay = insertShape(overlay, "Line", [p1 p2], Color="yellow", LineWidth=3);
    end
    overlay = insertShape(overlay, "FilledCircle", [points repmat(4, size(points, 1), 1)], Color="green");
    tiles{k} = imresize(overlay, [256 256]);
end
sheet = makeContactSheet(tiles, 4, [256 256]);
imwrite(sheet, outputFile);
end

function overlay = insertPoseOverlay(image, keypoints, valid, connections)
overlay = image;
valid = logical(valid);
for i = 1:size(connections, 1)
    a = connections(i, 1);
    b = connections(i, 2);
    if valid(a) && valid(b)
        overlay = insertShape(overlay, "Line", [keypoints(a, :) keypoints(b, :)], ...
            Color="yellow", LineWidth=3);
    end
end
for i = 1:size(keypoints, 1)
    if valid(i)
        overlay = insertShape(overlay, "FilledCircle", [keypoints(i, :) 4], ...
            Color="red", Opacity=1);
    end
end
end

function boxes = masksToBoxes(masks)
boxes = zeros(size(masks, 3), 4);
for i = 1:size(masks, 3)
    [rows, cols] = find(masks(:, :, i));
    if isempty(rows)
        boxes(i, :) = [1 1 2 2];
    else
        x1 = min(cols);
        y1 = min(rows);
        x2 = max(cols);
        y2 = max(rows);
        boxes(i, :) = [x1 y1 max(2, x2 - x1 + 1) max(2, y2 - y1 + 1)];
    end
end
end

function sheet = makeContactSheet(tiles, numCols, tileSize)
numRows = ceil(numel(tiles) / numCols);
sheet = uint8(255 * ones(numRows * tileSize(1), numCols * tileSize(2), 3));
for i = 1:numel(tiles)
    tile = imresize(tiles{i}, tileSize);
    if size(tile, 3) == 1
        tile = repmat(tile, 1, 1, 3);
    end
    row = floor((i - 1) / numCols);
    col = mod(i - 1, numCols);
    rr = row * tileSize(1) + (1:tileSize(1));
    cc = col * tileSize(2) + (1:tileSize(2));
    sheet(rr, cc, :) = tile;
end
end

%% ===================== VALIDATION AND UTILITIES ==========================
function validateSegmentationPairs(pairs, classIds, classNames)
objectCount = 0;
for i = 1:height(pairs)
    info = imfinfo(pairs.imageFilename(i));
    [~, labels] = readYoloSegmentationLabel(pairs.labelFilename(i), ...
        [info.Height info.Width], classIds, classNames);
    objectCount = objectCount + numel(labels);
end
fprintf("Segmentation images: %d, objects: %d, classes: %s\n", ...
    height(pairs), objectCount, strjoin(string(classIds) + "=" + classNames, ", "));
end

function validatePosePairs(pairs, keypointNames)
skeletonCount = 0;
for i = 1:height(pairs)
    info = imfinfo(pairs.imageFilename(i));
    anns = readYoloPoseLabel(pairs.labelFilename(i), [info.Height info.Width], keypointNames);
    skeletonCount = skeletonCount + numel(anns);
end
fprintf("Pose images: %d, skeletons: %d\n", height(pairs), skeletonCount);
end

function env = executionEnvironment()
if canUseGPU
    env = "gpu";
else
    env = "cpu";
end
end

function ensureDir(pathName)
if ~exist(pathName, "dir")
    mkdir(pathName);
end
end

function out = clamp(in, lo, hi)
out = min(max(in, lo), hi);
end

function value = defaultFlag(value)
% Keep run switches editable while avoiding constant-branch analyzer noise.
value = logical(value);
end
