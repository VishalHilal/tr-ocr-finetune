def compute_metrics(pred):
    from datasets import load_metric
    cer_metric = load_metric("cer")

    pred_ids = pred.predictions
    label_ids = pred.label_ids

    # Replace -100 with pad_token_id
    label_ids[label_ids == -100] = 0

    pred_str = pred.processor.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = pred.processor.batch_decode(label_ids, skip_special_tokens=True)

    cer = cer_metric.compute(predictions=pred_str, references=label_str)

    return {"cer": cer}
