# Speaker notes – Multi-Video Face Search

Open the slides with the **🎤 Presentation** button in the app, or double-click `presentation/index.html`.
Keys: **→ / Space** next · **←** back · **F** fullscreen · **L** Lao ↔ English. Print to PDF: Ctrl + P → "Save as PDF" (one slide per page).
Before presenting, fill in your name, your teacher's name and the date on slide 1 (in `index.html`, search for `EDIT ME`).

---

## 1. Title — lessons: –
**EN:** Good morning. My project is a Multi-Video Face Search System: you choose one face in a photo and the computer finds that person in several videos. It runs fully on my laptop and the whole interface is in Lao and English.
**ລາວ:** ສະບາຍດີ. ໂຄງການຂອງຂ້ອຍແມ່ນລະບົບຄົ້ນຫາໃບໜ້າໃນຫຼາຍວິດີໂອ: ເລືອກໃບໜ້າໜຶ່ງຈາກຮູບ ແລ້ວຄອມພິວເຕີຈະຊອກຫາຄົນນັ້ນໃນຫຼາຍວິດີໂອ. ທຸກຢ່າງເຮັດວຽກໃນແລັບທັອບຂອງຂ້ອຍ ແລະ ໜ້າຈໍມີທັງພາສາລາວ ແລະ ອັງກິດ.

## 2. Problem & objectives — lessons: 15, 16
**EN:** Looking for one person in many videos by hand is slow, and short appearances or small faces are easy to miss. My four objectives are: detect and pick the target face, search many videos automatically, show where and when the person appears with an adjustable match %, and use all 16 course topics.
**ລາວ:** ການຊອກຫາຄົນໜຶ່ງໃນຫຼາຍວິດີໂອດ້ວຍຕາ ໃຊ້ເວລາດົນ ແລະ ພາດງ່າຍ. ຈຸດປະສົງມີ 4 ຂໍ້: ກວດຫາ ແລະ ເລືອກໃບໜ້າເປົ້າໝາຍ, ຄົ້ນຫາໃນຫຼາຍວິດີໂອອັດຕະໂນມັດ, ສະແດງບ່ອນ ແລະ ເວລາທີ່ພົບ ພ້ອມ % ທີ່ປັບໄດ້, ແລະ ນຳໃຊ້ 16 ບົດຮຽນຂອງວິຊາ.

## 3. System workflow — lessons: 15, 16 (+2, 3, 5, 6, 9, 11)
**EN:** The pipeline has six steps: photo, face detection with YuNet, choosing the target, reading the videos frame by frame, matching with cosine similarity, and the results. The small numbers under each step show which lesson is used there; a star means it is part of the real search, not only the Lab.
**ລາວ:** ລະບົບມີ 6 ຂັ້ນຕອນ: ຮູບພາບ, ກວດຫາໃບໜ້າດ້ວຍ YuNet, ເລືອກເປົ້າໝາຍ, ອ່ານວິດີໂອເທື່ອລະເຟຣມ, ຈັບຄູ່ດ້ວຍ cosine similarity ແລະ ຜົນຮັບ. ຕົວເລກນ້ອຍໃຕ້ແຕ່ລະຂັ້ນ ບອກວ່າໃຊ້ບົດຮຽນໃດ; ດາວ ໝາຍເຖິງໃຊ້ໃນການຄົ້ນຫາແທ້.

## 4. Technologies & models — lesson: 16
**EN:** The app uses Python, OpenCV, Streamlit, NumPy and Pandas, nothing else. YuNet is a very small detector that gives a box and five landmarks per face; SFace turns an aligned 112×112 face into 128 numbers. Both models come from the OpenCV Zoo and run on the CPU.
**ລາວ:** ແອັບໃຊ້ Python, OpenCV, Streamlit, NumPy ແລະ Pandas ເທົ່ານັ້ນ. YuNet ເປັນຕົວກວດຫາຂະໜາດນ້ອຍ ໃຫ້ກອບ ແລະ 5 ຈຸດສຳຄັນ; SFace ປ່ຽນໃບໜ້າ 112×112 ເປັນ 128 ຕົວເລກ. ທັງສອງມາຈາກ OpenCV Zoo ແລະ ເຮັດວຽກໃນ CPU.

## 5. Course topic coverage map — lessons: 1–16
**EN:** This map shows all 16 lessons and where each one is in the app. The starred lessons are also used in the real face search, for example CLAHE on the Y channel and the Gaussian filter. I can click any topic to jump to the slide that explains it.
**ລາວ:** ແຜນທີ່ນີ້ສະແດງ 16 ບົດຮຽນ ແລະ ບ່ອນທີ່ຢູ່ໃນແອັບ. ບົດທີ່ມີດາວ ໃຊ້ໃນການຄົ້ນຫາແທ້ນຳ ເຊັ່ນ CLAHE ໃນຊ່ອງ Y ແລະ ຕົວກັ່ນຕອງ Gaussian. ກົດບົດຮຽນໃດກໍໄດ້ ເພື່ອໄປສະໄລ້ທີ່ອະທິບາຍ.

## 6. Image basics & color — lessons: 1, 2, 3, 11
**EN:** These screenshots come from the CV Lab of the app: black-and-white with a threshold, grayscale with the weighted formula, histograms, and the YCrCb channels. Grayscale is the input for ORB, SIFT and template matching, and YCrCb lets us improve brightness without changing the colors.
**ລາວ:** ພາບໜ້າຈໍເຫຼົ່ານີ້ມາຈາກຫ້ອງທົດລອງ CV ຂອງແອັບ: ຮູບຂາວດຳ, ສີເທົາດ້ວຍສູດຖ່ວງນ້ຳໜັກ, ຮິສໂຕແກຣມ ແລະ ຊ່ອງ YCrCb. ສີເທົາເປັນຂໍ້ມູນເຂົ້າຂອງ ORB, SIFT ແລະ template matching; YCrCb ຊ່ວຍປັບຄວາມສະຫວ່າງໂດຍບໍ່ປ່ຽນສີ.

## 7. Image enhancement — lessons: 4, 5, 6, 7, 8
**EN:** Otsu finds the threshold automatically by maximising the between-class variance. CLAHE and the Gaussian filter are optional steps before face detection in the real search. Morphology cleans the binary image, and Canny gives thin edges using two thresholds.
**ລາວ:** Otsu ຊອກຫາຄ່າເກນອັດຕະໂນມັດ ໂດຍເລືອກບ່ອນທີ່ຄວາມແປຜັນລະຫວ່າງກຸ່ມສູງສຸດ. CLAHE ແລະ Gaussian ເປັນຂັ້ນຕອນເລືອກໄດ້ ກ່ອນກວດຫາໃບໜ້າໃນການຄົ້ນຫາແທ້. Morphology ທຳຄວາມສະອາດຮູບ binary ແລະ Canny ໃຫ້ຂອບບາງດ້ວຍສອງຄ່າເກນ.

## 8. Features & matching — lessons: 9, 10, 12, 13, 14
**EN:** Template matching finds the selected face crop again in the reference photo. Harris finds corners, ORB and SIFT find keypoints, and BFMatcher with Lowe's ratio test keeps only clear matches. The chart shows how many matches survive rotation and scaling — this is invariance. These methods are not used to recognise faces; SFace does that.
**ລາວ:** Template matching ຊອກຫາຮູບໃບໜ້າທີ່ເລືອກຄືນໃນຮູບອ້າງອີງ. Harris ຊອກຫາມຸມ, ORB ແລະ SIFT ຊອກຫາຈຸດສຳຄັນ, BFMatcher ກັບ ratio test ຂອງ Lowe ເກັບສະເພາະຄູ່ທີ່ຊັດເຈນ. ກຣາຟສະແດງວ່າມີຈັກຄູ່ທີ່ຍັງເຫຼືອເມື່ອໝຸນ ແລະ ປ່ຽນຂະໜາດ. ວິທີເຫຼົ່ານີ້ບໍ່ໄດ້ໃຊ້ຈຳແນກໃບໜ້າ – ນັ້ນແມ່ນ SFace.

## 9. Video & face recognition — lessons: 15, 16 (+2, 5, 6, 11)
**EN:** The video is read frame by frame and only every N-th frame is processed; its time is the frame index divided by FPS. YuNet finds the faces, SFace gives 128 numbers, and the cosine similarity times 100 becomes the match %. At 36% or more a face is accepted, between 28 and 36% it needs review — and this is a similarity score, not a probability.
**ລາວ:** ວິດີໂອຖືກອ່ານເທື່ອລະເຟຣມ ແລະ ປະມວນຜົນສະເພາະທຸກໆ N ເຟຣມ; ເວລາ = ລຳດັບເຟຣມ ÷ FPS. YuNet ຊອກໃບໜ້າ, SFace ໃຫ້ 128 ຕົວເລກ ແລະ cosine similarity × 100 ກາຍເປັນ % ຄວາມຄ້າຍຄື. ຕັ້ງແຕ່ 36% ຂຶ້ນໄປ = ຍອມຮັບ, 28–36% = ຕ້ອງກວດສອບ – ນີ້ແມ່ນຄະແນນຄວາມຄ້າຍຄື ບໍ່ແມ່ນຄວາມເປັນໄປໄດ້.

## 10. Demo & results — lessons: 15, 16
**EN:** Here is the app in Lao and English, and a selected result with its frame and the video starting at that time. The speed numbers are real measurements on this laptop. Precision, recall and F1 will be added after I finish the five test cases in TESTING.md.
**ລາວ:** ນີ້ແມ່ນແອັບໃນພາສາລາວ ແລະ ອັງກິດ, ແລະ ຜົນທີ່ເລືອກ ພ້ອມເຟຣມ ແລະ ວິດີໂອທີ່ເລີ່ມຈາກເວລານັ້ນ. ຕົວເລກຄວາມໄວແມ່ນວັດຈິງໃນແລັບທັອບນີ້. Precision, recall ແລະ F1 ຈະເພີ່ມຫຼັງຈາກທົດສອບ 5 ກໍລະນີໃນ TESTING.md.
*(If you demo live: Reference Face → register a face → Person Search opens → tick videos → Search → the Dashboard opens with the clips.)*

## 11. Limitations & future work — lessons: –
**EN:** Dark scenes, side views and very small faces give lower or unreliable scores, and long videos take time on a CPU. For privacy, everything stays on the computer, the embedding only lives in the session, and one button deletes all data. Next steps could be several reference photos per person and tracking faces between frames.
**ລາວ:** ບ່ອນມືດ, ໃບໜ້າຂ້າງ ແລະ ໃບໜ້ານ້ອຍຫຼາຍ ໃຫ້ຄະແນນຕ່ຳ ຫຼື ບໍ່ໜ້າເຊື່ອຖື, ແລະ ວິດີໂອຍາວໃຊ້ເວລາໃນ CPU. ດ້ານຄວາມເປັນສ່ວນຕົວ ທຸກຢ່າງຢູ່ໃນເຄື່ອງ, embedding ຢູ່ສະເພາະໃນການໃຊ້ງານຄັ້ງນັ້ນ ແລະ ປຸ່ມດຽວລຶບຂໍ້ມູນທັງໝົດ. ຕໍ່ໄປອາດໃຊ້ຫຼາຍຮູບຕໍ່ຄົນ ແລະ ຕິດຕາມໃບໜ້າລະຫວ່າງເຟຣມ.

## 12. Conclusion & Q&A — lessons: 1–16
**EN:** The project is a working, local, bilingual face search. What I learned is that every lesson of the course is a building block: the image lessons prepare the frames and explain what the models see, and detection and recognition put it together. Thank you — I am happy to answer questions.
**ລາວ:** ໂຄງການນີ້ແມ່ນລະບົບຄົ້ນຫາໃບໜ້າທີ່ເຮັດວຽກໄດ້ຈິງ ໃນເຄື່ອງ ແລະ ສອງພາສາ. ສິ່ງທີ່ຂ້ອຍໄດ້ຮຽນຮູ້ຄື ທຸກບົດຮຽນຂອງວິຊາແມ່ນສ່ວນປະກອບ: ບົດຮຽນຮູບພາບກຽມເຟຣມ ແລະ ອະທິບາຍສິ່ງທີ່ແບບຈຳລອງເຫັນ, ແລະ ການກວດຫາ ແລະ ຈຳແນກ ລວມທຸກຢ່າງເຂົ້າກັນ. ຂອບໃຈ – ຍິນດີຕອບຄຳຖາມ.
