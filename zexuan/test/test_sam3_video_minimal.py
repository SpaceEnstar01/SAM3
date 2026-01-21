import os
import torch
import sam3

from sam3.model_builder import build_sam3_video_predictor

def main():
    video_path = "/media/disk/A/X/lab2/sam3/zexuan/test/test_video.mp4"

    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)

    print("Building SAM3 video predictor")

    gpus_to_use = range(torch.cuda.device_count())
    predictor = build_sam3_video_predictor(gpus_to_use=gpus_to_use)

    print("Starting session")
    response = predictor.handle_request(
        request=dict(
            type="start_session",
            resource_path=video_path,
        )
    )
    session_id = response["session_id"]

    print("Adding text prompt")
    response = predictor.handle_request(
        request=dict(
            type="add_prompt",
            session_id=session_id,
            frame_index=0,
            text="person",
        )
    )

    print("Propagating through video")
    frame_counter = 0
    for resp in predictor.handle_stream_request(
        request=dict(
            type="propagate_in_video",
            session_id=session_id,
        )
    ):
        frame_idx = resp["frame_index"]
        frame_counter += 1
        if frame_idx % 30 == 0:
            print("Processed frame", frame_idx)

    print("Total processed frames:", frame_counter)

    print("Closing session")
    predictor.handle_request(
        request=dict(
            type="close_session",
            session_id=session_id,
        )
    )

    print("Shutting down predictor")
    predictor.shutdown()

    print("Done")

if __name__ == "__main__":
    main()



