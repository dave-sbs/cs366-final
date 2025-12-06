# PlantDoc Dataset: A comprehensive analysis of capabilities and critical limitations

PlantDoc is a plant disease detection dataset containing **2,598 images** across **13 plant species** and **27 classes**, created by researchers at the Indian Institute of Technology Gandhinagar in 2019-2020. While the dataset has achieved significant academic impact with **465 citations** and widespread use in computer vision research, it suffers from critical quality issues including lack of expert annotation, severe labeling errors, and poor real-world generalization (59% cross-dataset accuracy). The dataset was designed to bridge the gap between laboratory-controlled datasets and field conditions, but research shows it fails to adequately address this challenge, with newer datasets like FieldPlant demonstrating superior performance through proper plant pathologist supervision and authentic field collection.

The original paper reported up to 31% improvement in classification accuracy for real-world scenarios compared to lab-only training datasets like PlantVillage. However, subsequent research reveals that models trained on PlantDoc still exhibit 30-40% accuracy drops when deployed in true field conditions, indicating the dataset's fundamental limitations persist despite its "in-the-wild" positioning. State-of-the-art models have pushed performance to 98.1% accuracy (E-ResNet with superlet transform), yet practical deployment remains challenging due to the dataset's inherent quality issues.

## Dataset contents and technical specifications

PlantDoc provides both an **object detection version** with 8,595 bounding box annotations and a **cropped version** for classification tasks. The dataset covers **13 plant species**: apple, bell pepper, blueberry, cherry, corn, grape, peach, potato, raspberry, soybean, squash, strawberry, and tomato. Disease coverage includes **17 distinct conditions** such as apple scab, corn leaf blight, grape black rot, potato early/late blight, squash powdery mildew, and seven tomato diseases (bacterial spot, early blight, late blight, mosaic virus, yellow virus, Septoria leaf spot, and mold). The remaining 10 classes represent healthy leaves from each plant species.

Images are stored in **JPG/JPEG format** with variable resolution to reflect real-world conditions. Unlike laboratory datasets with uniform backgrounds, PlantDoc intentionally includes natural lighting, background noise (soil, other plants, hands), and multiple leaves per image. The dataset splits into approximately **2,251-2,360 training images** (90.8%) and **231-238 test images** (9.2%). Annotations follow PASCAL VOC format with XML files containing bounding box coordinates, with requirements that boxes encompass entire leaves and maintain minimum size of 1/8th the total image area.

The dataset was created through an extensive filtering process starting with **20,900 images** scraped from Google Images and Ecosia. Four annotators reduced this to 2,598 final images based on guidelines from the American Phytopathological Society and peer-reviewed literature, removing duplicates and classes with fewer than 50 samples. Manual annotation using the LabelImg tool required approximately **300 human hours**. The dataset is available under **Creative Commons Attribution 4.0 International license** through multiple platforms including GitHub (official repositories for both object detection and cropped versions), Roboflow (with 28 corrected annotations and 5 previously unlabeled images), Kaggle, Papers with Code, and Dataset Ninja.

The research team consisted of Davinder Singh, Naman Jain, Pranjali Jain, Pratik Kayal, Sudhakar Kumawat, and Nipun Batra from IIT Gandhinagar. The work was published as an arXiv preprint in November 2019 (arXiv:1911.10317) and accepted at the ACM India Joint International Conference on Data Science and Management of Data (CoDS-COMAD 2020) held in Hyderabad.

### Class distribution reveals significant imbalances

The dataset exhibits notable class imbalance despite improvements over PlantVillage. Analysis shows corn leaf blight leads with **186 images**, followed by tomato Septoria leaf spot (148 images), squash powdery mildew (128 images), and raspberry leaf (118 images). Object counts vary even more dramatically, with tomato leaf yellow virus containing **818 labeled objects**, blueberry leaf at 777 objects, and peach leaf at 608 objects. This imbalance means some classes have barely met the 50-image threshold while others contain 3-4 times more data, creating training biases that favor majority classes.

Different distribution versions report between 2,482-2,598 images and 27-30 classes depending on how variants are counted. The Roboflow version addressed quality issues by correcting 28 erroneous annotations where bounding boxes extended beyond frame boundaries or had zero-pixel dimensions, plus labeling 5 previously unlabeled images. These variations underscore consistency problems across different dataset versions.

## Academic research applications and performance benchmarks

PlantDoc has become a cornerstone benchmark for evaluating deep learning models on real-world plant disease detection. Research activity shows clear evolutionary phases: basic CNN benchmarking (2020-2021), YOLO-focused object detection dominance (2022-2023), advanced hybrid architectures (2024), and foundation models with vision-language capabilities (2025). The dataset serves multiple research purposes including disease classification, object detection, transfer learning, cross-domain generalization testing, mobile deployment optimization, and standardized algorithm comparison.

### Convolutional neural networks establish performance baselines

Early CNN experiments established baseline performance levels. **ResNet architectures** showed progressive improvement: ResNet18 achieved 58.9% test accuracy, ResNet50 reached 66.5%, while ResNet50 enhanced with attention modules achieved **96.4% accuracy** (Cheng et al., 2023). The E-ResNet variant incorporating VGG components with superlet transform and feature extraction (LBP, HOG, GLCM) achieved the highest reported classification accuracy of **98.1%**.

**EfficientNet models** demonstrated competitive performance with EfficientNet-B0 at 64.4% baseline and EfficientNet-B3 reaching **73.31%** on PlantDoc alone, improving to **80.19%** when combined with additional web-sourced data (2025 study). A color-aware two-branch DCNN feeding CIE Lab color space instead of RGB achieved 76.91% accuracy. DenseNet201 appeared in multiple ensemble approaches and cross-dataset evaluations. MobileNet, optimized for mobile devices, achieved only 32.8% mAP, highlighting the challenge of balancing accuracy with computational efficiency.

### YOLO architectures dominate object detection research

The YOLO family has been extensively tested for disease detection and localization. **YOLOv3** achieved 53.08% mAP while **YOLOv4** improved slightly to 55.45% mAP (Shill and Rahman, 2021). **YOLOv5** variants showed 53.5% mAP for the standard version and 58.2% mAP with improvements. Comparative studies combining PlantDoc with PlantVillage data pushed YOLOv5 to 92.7% accuracy, reaching 93.1% after hyperparameter optimization.

**YOLOv7** marked significant advancement with **71% mAP**, 6.8ms inference time, and 75.1 MB model size in the 2023 IEEE study. Enhanced versions incorporating APEIOU loss achieved **96.75% mAP** with 97.64% precision and 89.69% recall. **YOLOv8** consistently outperformed YOLOv7 in multiple studies, with specialized variants like SerpensGate-YOLOv8 (featuring Dynamic Snake Convolution and SPPELAN modules) and DM-YOLO showing 3.2% mAP50 improvement over baseline. Recent studies also evaluated YOLO-NAS and YOLOX architectures in comprehensive comparison frameworks.

### Vision transformers and foundation models achieve state-of-the-art

Vision Transformers initially showed modest cross-domain performance with **ViT-Base achieving 48%** accuracy when trained on PlantVillage and tested on PlantDoc. However, combining ViT with Mixture of Experts (MoE) improved cross-domain accuracy to **68%**, representing a 20% improvement through enhanced architectural design. The ICVT (Inception Convolutional Vision Transformer) achieved 99.94% on PlantVillage but only 77.54% on PlantDoc, demonstrating the dataset's challenging nature. Hybrid models like Tranvolution combined ViT and CNN architectures for superior performance, while EfficientRMT-Net merged Vision Transformer with ResNet-50 using depth-wise convolution.

**SCOLD (Soft-target COntrastive learning for Leaf Disease identification)** represents the current state-of-the-art, listed as the top performer on Papers with Code. This vision-language foundation model trained on **186,000+ image-caption pairs** with 97 concepts outperforms OpenAI-CLIP-L, BioCLIP, and SigLIP2 in zero-shot and few-shot scenarios. ConMamba (2025) introduced a Contrastive Vision Mamba framework with dual-level contrastive learning and dynamic uncertainty-based loss balancing, tested across PlantVillage, PlantDoc, and Citrus datasets. These foundation models signal a paradigm shift from traditional supervised learning to self-supervised and vision-language approaches.

### Novel architectural innovations push boundaries

Researchers developed numerous innovations specifically for PlantDoc's challenges. **Dynamic Snake Convolution (DySnakeConv)** enhanced detection of intricate disease features in irregular patterns. Adding a fourth prediction head to YOLOv7 improved small target detection, while SPD-MP subsampling modules mitigated information loss during downsampling. Graph Convolutional Networks appeared in PND-Net, achieving 84.30% accuracy with Xception backbone. Position attention modules, Super Token Attention (STA), and Soft-SimAM attention mechanisms addressed the dataset's complex backgrounds and subtle disease features.

Training innovations included soft-target contrastive learning in SCOLD to reduce model overconfidence, context-aware adaptation for subtle disease feature sensitivity, entropy and orthogonal regularization in ViT+MoE, and hyperparameter evolution techniques. Dataset enhancement methods combined PlantDoc with web-scraped images, synthetic data from GANs and neural style transfer, and patch-based analysis with SimCLR for self-supervised learning.

### Performance benchmark summary shows wide variation

| Model/Approach | Accuracy/mAP | Year | Key Innovation |
|----------------|--------------|------|----------------|
| E-ResNet with superlet | 98.1% | Recent | Feature extraction fusion |
| VGGNet fusion | 97.4% | 2022 | Color-aware architecture |
| Enhanced YOLOv7 | 96.75% mAP | 2023 | APEIOU loss function |
| ResNet50+attention | 96.4% | 2023 | Position attention module |
| YOLOv5 optimized | 93.1% | Recent | Hyperparameter tuning |
| PND-Net | 84.30% | Recent | Graph convolutional networks |
| EfficientNet-B3 combined | 80.19% | 2025 | Multi-dataset training |
| ICVT | 77.54% | Recent | Hybrid transformer |
| YOLOv7 standard | 71% mAP | 2023 | Baseline YOLO |
| ViT+MoE cross-domain | 68% | 2025 | Mixture of experts |
| ResNet50 | 66.5% | Baseline | Standard CNN |

The 31.6% gap between best and baseline performance demonstrates both the dataset's difficulty and the rapid advancement in deep learning architectures. However, these within-dataset results mask severe cross-domain generalization issues.

## Comparison with PlantVillage reveals critical trade-offs

PlantVillage contains **54,306 images** with uniform controlled backgrounds versus PlantDoc's **2,598 images** with natural conditions. PlantVillage achieves 95-99% within-dataset accuracy but models trained exclusively on it show catastrophic performance drops to below 40% on real-world data. The original Mohanty et al. (2016) study reported 99.35% accuracy on PlantVillage test data, but accuracy plummeted below 40% when tested on "in-the-wild" images.

Cross-dataset evaluation reveals substantial distribution shifts. Models trained on PlantVillage and tested on PlantDoc show dramatic accuracy degradation: **InceptionV3 drops to 41%**, ViT-Base to 48%, and EfficientNet to 43%. KL divergence analysis using ResNet50 features confirms significant distributional disparities between datasets. PlantDoc exhibits higher mean intensity in green and blue channels with increased variability, reflecting its diverse image sources versus PlantVillage's controlled laboratory capture.

Class composition differs substantially. PlantVillage suffers from extreme imbalance with **tomato samples accounting for 43.4%** of total images, creating strong bias toward overrepresented classes. PlantDoc distributes more evenly across 13 species, though significant imbalances remain. PlantVillage features single leaves on uniform backgrounds per image, while PlantDoc often contains multiple leaves with complex natural backgrounds—closer to real agricultural conditions but introducing annotation and detection challenges.

Recent research increasingly combines both datasets to leverage their complementary strengths. Studies merging PlantDoc's realistic conditions with PlantVillage's scale achieve improved robustness. Enhanced YOLOv7 trained on 811 PlantVillage plus 189 PlantDoc images (expanded to 5,000 with augmentation) demonstrated superior performance to single-dataset training. This hybrid approach represents current best practice, acknowledging that neither dataset alone sufficiently prepares models for real-world deployment.

## Critical limitations and quality deficiencies

### Lack of expert annotation represents the most severe flaw

The absence of plant pathologist involvement during annotation constitutes PlantDoc's most damaging limitation, extensively documented across multiple research papers. **Frontiers in Plant Science (2025)** states: "Due to the absence of sufficient domain expertise during annotation, some images are incorrectly labeled, which can degrade model performance." The **FieldPlant paper (IEEE Access, 2023)** concurs: "The absence of plant pathologists during the annotation process may have resulted in misclassification." **Plant Methods (2025)** notes: "Datasets like PlantDoc have been found to contain misclassified images due to the lack of domain expertise during annotation, which hinders the performance of deep learning models."

This fundamental quality issue manifests in multiple ways. Images exhibit **multiple diseases but receive single-class labels**, creating ambiguity during training. Composite images containing five distinct subimages depicting different diseases are treated as single data points, misleading models during learning by conflating multiple disease features. Researchers report having to manually split composite images or remove them entirely to improve training. The annotation methodology allocated only approximately **7 minutes per image** (300 hours ÷ 2,598 images), insufficient time for careful expert analysis of subtle disease symptoms.

### Small scale and severe class imbalance constrain effectiveness

At only **2,598 images**, PlantDoc is considerably smaller than competing datasets: PlantVillage contains 54,306 images and the newer FieldPlant provides 5,170 images. This limited size restricts the dataset's ability to capture disease variability across different growth stages, severity levels, environmental conditions, and plant varieties. Some classes contain as few as **50 images**—the minimum threshold researchers set before removing classes entirely—while others exceed 180 images, creating severe imbalance.

This distribution skew biases models toward majority classes and produces poor performance on minority classes. As DebuggerCafe analysis notes: "Plant disease detection already being a difficult problem, and an unbalanced dataset makes it even more challenging." The small test set of only **231-238 images** leads to high evaluation variance, making benchmark comparisons unstable. Different papers report baseline accuracies ranging from 59% to 80% depending on experimental setup, indicating lack of standardized evaluation protocols.

### Training-test inconsistencies undermine model development

A particularly damaging issue involves **major content inconsistencies between training and test sets**. The MDPI Machine Learning Journal (2024) documents: "A notable issue in the PlantDoc dataset is the inconsistency in image content across the training and testing sets. For example, the 'Apple leaf' class features numerous images of whole apples in the training set, while the test set contains only close-up images of leaves. This inconsistency hinders a model's ability to accurately detect diseases."

This fundamental flaw means models learn to recognize whole fruits or irrelevant content during training but are evaluated on leaf close-ups during testing, causing artificial performance degradation unrelated to disease detection capability. Researchers report having to manually remove images containing whole fruits, hands, or other irrelevant content before conducting experiments. The presence of **multiple diseases within single images** compounds this problem, as models receive contradictory supervisory signals from mislabeled multi-disease instances.

### Controlled environment bias contradicts "in-the-wild" claims

Despite marketing as an "in-the-wild" dataset addressing laboratory limitations, PlantDoc actually **contains significant controlled environment imagery**. The FieldPlant paper (2023) notes: "This dataset includes some laboratory images," while MDPI (2024) states: "Most images were collected in controlled environments, which could hinder a model's ability to generalise its performance to the varied and intricate ways plant diseases manifest in the fields."

This mixed provenance creates inconsistent environmental characteristics. Internet-scraped images include both professional laboratory photography with clean backgrounds and amateur field photography with natural conditions. Some images feature white or uniform backgrounds contradicting the dataset's stated purpose. The lack of controlled data collection protocols—images sourced opportunistically from Google Images and Ecosia—means unknown and variable capture conditions, lighting quality, camera equipment, and disease documentation standards.

### Generalization failure undermines practical deployment

Cross-dataset evaluation reveals **catastrophic generalization failures** that question PlantDoc's real-world applicability. When models are trained on PlantDoc and tested on independently collected web data, DenseNet201 achieves only **59.13% accuracy**—a dramatic drop indicating the dataset's narrow distribution. Training on alternative data and testing on PlantDoc yields similar poor results, demonstrating bidirectional generalization failure.

Specific challenging classes show particularly severe problems. **Corn leaf blight and corn leaf healthy** display significantly lower F1-scores across models, reflecting substantial distributional differences. Multiple tomato disease classes show confusion, while corn grey leaf spot consistently underperforms. The IEEE FieldPlant study found: "The models trained on this dataset have very low accuracies when running on field images with complex backgrounds and multiple leaves per image"—precisely the conditions PlantDoc was designed to address.

The comparison with FieldPlant is revealing. FieldPlant's **5,170 images collected directly from plantations** under plant pathologist supervision with 8,629 individually annotated leaves consistently yields superior model performance. Classification tasks on FieldPlant outperform PlantDoc despite similar image counts, demonstrating that proper expert supervision and authentic field collection methodology produce higher-quality training data.

### Technical and methodological issues compound core problems

PlantDoc suffers from numerous technical flaws. **File naming contains illegal characters** preventing Windows users from cloning the repository (GitHub Issue #3), as filenames like "IMG_1629.JPG?1507122477.jpg" violate Windows filesystem constraints. Dataset versions show inconsistent counts: the paper claims 2,598 images but actual distributions contain 2,482-2,569 images depending on source.

The bounding box annotation methodology imposes an arbitrary threshold requiring boxes ≥1/8th image size, potentially excluding small but clinically significant disease manifestations. Multiple leaves per image receive inconsistent labeling, with some diseased leaves unmarked while others are carefully annotated. The Roboflow version had to correct **28 annotations with bounding boxes out of frame or having zero-pixel dimensions**, indicating poor quality control during initial annotation.

### Research community consensus on improvements needed

Analysis across multiple survey papers and critical evaluations reveals consistent recommendations. Researchers unanimously call for **mandatory plant pathologist involvement** throughout data collection, annotation, and validation. Dataset scale must increase to **10,000+ images minimum** to support robust deep learning. Classes require better balancing with more samples for minority categories.

The dataset needs **consistent image content policies** separating leaf images from whole plants or fruits, and training-test splits must maintain distributional similarity. Removal of laboratory images would create authentic field-only conditions matching the dataset's stated purpose. Disease severity levels should be documented and balanced across early, moderate, and advanced stages. Geographic diversity through multi-location collection would capture environmental variability absent from internet-scraped data.

Standardized benchmark protocols are essential for fair comparison across papers. The current wild variation in reported baseline performance (59-80% range) makes it difficult to assess genuine algorithmic improvements versus experimental differences. More rigorous filtering and validation processes could reduce labeling errors, though ideally expert re-annotation of the entire dataset would address quality issues comprehensively.

## Conclusion: A pioneering but fundamentally flawed benchmark

PlantDoc represents an important early attempt to bridge the laboratory-to-field gap in plant disease detection datasets, achieving substantial academic impact with 465 citations and widespread use across computer vision research from 2020-2025. The dataset's provision of natural backgrounds, multiple leaves per image, and variable lighting conditions addresses legitimate criticisms of overly controlled benchmarks like PlantVillage. State-of-the-art methods have pushed performance to 98.1% accuracy through sophisticated architectures combining transformers, attention mechanisms, and advanced feature extraction.

However, the dataset suffers from critical quality deficiencies that fundamentally undermine its utility for real-world agricultural applications. **The absence of plant pathologist supervision** during annotation has produced widespread labeling errors, ambiguous multi-disease images, and misclassified samples that degrade model training. The **small scale of 2,598 images** with severe class imbalances prevents adequate representation of disease variability. **Training-test inconsistencies**—such as whole fruits in training versus leaf close-ups in testing—create artificial evaluation challenges unrelated to disease detection capability.

Most damning is the **generalization failure**: models trained on PlantDoc achieve only 59% accuracy on external field data, indicating the dataset's distribution remains narrow despite "in-the-wild" claims. The mixed presence of controlled laboratory images contradicts the dataset's stated purpose. Newer datasets like FieldPlant, with authentic field collection and expert supervision, consistently demonstrate superior performance, suggesting PlantDoc's methodology is fundamentally inadequate.

The research community's current consensus treats PlantDoc as a **useful baseline requiring significant augmentation** through combination with other datasets, extensive data augmentation, or domain adaptation techniques. Multiple papers from 2023-2025 explicitly develop methods to overcome PlantDoc's limitations rather than relying on it directly. For practitioners, models trained solely on PlantDoc are generally unsuitable for real-world deployment without substantial additional training data or transfer learning from more robust sources.

PlantDoc's lasting contribution lies in highlighting the laboratory-to-field challenge and providing an accessible benchmark that exposed computer vision models' brittleness to environmental variation. However, its execution—particularly the absence of domain expertise during creation—serves as a cautionary example of how dataset quality fundamentally constrains downstream model performance regardless of architectural sophistication. Future plant disease datasets must prioritize expert involvement, larger scale, geographic diversity, and rigorous quality control to enable reliable agricultural AI deployment.