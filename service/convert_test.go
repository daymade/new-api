package service

import (
	"testing"

	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/dto"
	relaycommon "github.com/QuantumNous/new-api/relay/common"
	"github.com/stretchr/testify/require"
)

func TestStreamResponseOpenAI2Claude_FirstChunkParallelToolCalls(t *testing.T) {
	info := &relaycommon.RelayInfo{
		SendResponseCount: 1,
		ClaudeConvertInfo: &relaycommon.ClaudeConvertInfo{
			LastMessagesType: relaycommon.LastMessageTypeNone,
		},
	}

	idx0, idx1 := 0, 1
	firstChunk := &dto.ChatCompletionsStreamResponse{
		Id:    "chatcmpl-parallel-1",
		Model: "test-model",
		Choices: []dto.ChatCompletionsStreamResponseChoice{
			{
				Index: 0,
				Delta: dto.ChatCompletionsStreamResponseChoiceDelta{
					ToolCalls: []dto.ToolCallResponse{
						{
							Index: &idx0,
							ID:    "call_a",
							Type:  "function",
							Function: dto.FunctionResponse{
								Name:      "get_weather",
								Arguments: `{"city":`,
							},
						},
						{
							Index: &idx1,
							ID:    "call_b",
							Type:  "function",
							Function: dto.FunctionResponse{
								Name:      "get_time",
								Arguments: `{"tz":`,
							},
						},
					},
				},
			},
		},
	}

	events1 := StreamResponseOpenAI2Claude(firstChunk, info)
	require.Len(t, events1, 5)
	require.Equal(t, "message_start", events1[0].Type)

	require.Equal(t, "content_block_start", events1[1].Type)
	require.NotNil(t, events1[1].Index)
	require.Equal(t, 0, *events1[1].Index)
	require.Equal(t, "tool_use", events1[1].ContentBlock.Type)
	require.Equal(t, "call_a", events1[1].ContentBlock.Id)
	require.Equal(t, "get_weather", events1[1].ContentBlock.Name)

	require.Equal(t, "content_block_delta", events1[2].Type)
	require.NotNil(t, events1[2].Index)
	require.Equal(t, 0, *events1[2].Index)
	require.Equal(t, "input_json_delta", events1[2].Delta.Type)
	require.NotNil(t, events1[2].Delta.PartialJson)
	require.Equal(t, `{"city":`, *events1[2].Delta.PartialJson)

	require.Equal(t, "content_block_start", events1[3].Type)
	require.NotNil(t, events1[3].Index)
	require.Equal(t, 1, *events1[3].Index)
	require.Equal(t, "tool_use", events1[3].ContentBlock.Type)
	require.Equal(t, "call_b", events1[3].ContentBlock.Id)
	require.Equal(t, "get_time", events1[3].ContentBlock.Name)

	require.Equal(t, "content_block_delta", events1[4].Type)
	require.NotNil(t, events1[4].Index)
	require.Equal(t, 1, *events1[4].Index)
	require.Equal(t, "input_json_delta", events1[4].Delta.Type)
	require.NotNil(t, events1[4].Delta.PartialJson)
	require.Equal(t, `{"tz":`, *events1[4].Delta.PartialJson)

	require.Equal(t, 1, info.ClaudeConvertInfo.ToolCallMaxIndexOffset)
	require.Equal(t, 1, info.ClaudeConvertInfo.Index)

	// Continuation chunk for both parallel tool calls
	info.SendResponseCount = 2
	secondChunk := &dto.ChatCompletionsStreamResponse{
		Id:    "chatcmpl-parallel-1",
		Model: "test-model",
		Choices: []dto.ChatCompletionsStreamResponseChoice{
			{
				Index: 0,
				Delta: dto.ChatCompletionsStreamResponseChoiceDelta{
					ToolCalls: []dto.ToolCallResponse{
						{
							Index: &idx0,
							Function: dto.FunctionResponse{
								Arguments: `"Shanghai"}`,
							},
						},
						{
							Index: &idx1,
							Function: dto.FunctionResponse{
								Arguments: `"UTC"}`,
							},
						},
					},
				},
			},
		},
	}

	events2 := StreamResponseOpenAI2Claude(secondChunk, info)
	require.Len(t, events2, 2)
	require.Equal(t, "content_block_delta", events2[0].Type)
	require.Equal(t, 0, *events2[0].Index)
	require.Equal(t, `"Shanghai"}`, *events2[0].Delta.PartialJson)
	require.Equal(t, "content_block_delta", events2[1].Type)
	require.Equal(t, 1, *events2[1].Index)
	require.Equal(t, `"UTC"}`, *events2[1].Delta.PartialJson)

	// Final chunk closes both tool blocks cleanly
	info.SendResponseCount = 3
	finishReason := "tool_calls"
	finalChunk := &dto.ChatCompletionsStreamResponse{
		Id:    "chatcmpl-parallel-1",
		Model: "test-model",
		Choices: []dto.ChatCompletionsStreamResponseChoice{
			{
				Index:        0,
				FinishReason: &finishReason,
			},
		},
		Usage: &dto.Usage{
			PromptTokens:     10,
			CompletionTokens: 20,
		},
	}

	events3 := StreamResponseOpenAI2Claude(finalChunk, info)
	require.Len(t, events3, 4)
	require.Equal(t, "content_block_stop", events3[0].Type)
	require.Equal(t, 0, *events3[0].Index)
	require.Equal(t, "content_block_stop", events3[1].Type)
	require.Equal(t, 1, *events3[1].Index)
	require.Equal(t, "message_delta", events3[2].Type)
	require.Equal(t, "tool_use", *events3[2].Delta.StopReason)
	require.Equal(t, "message_stop", events3[3].Type)
	require.True(t, info.ClaudeConvertInfo.Done)
}

func TestStreamResponseOpenAI2Claude_FirstChunkSingleToolCallAndPlainTextRegression(t *testing.T) {
	// Single tool call on first chunk (no arguments yet)
	infoSingle := &relaycommon.RelayInfo{
		SendResponseCount: 1,
		ClaudeConvertInfo: &relaycommon.ClaudeConvertInfo{
			LastMessagesType: relaycommon.LastMessageTypeNone,
		},
	}
	idx0 := 0
	singleEvents := StreamResponseOpenAI2Claude(&dto.ChatCompletionsStreamResponse{
		Id:    "chatcmpl-single-1",
		Model: "test-model",
		Choices: []dto.ChatCompletionsStreamResponseChoice{
			{
				Index: 0,
				Delta: dto.ChatCompletionsStreamResponseChoiceDelta{
					ToolCalls: []dto.ToolCallResponse{
						{
							Index: &idx0,
							ID:    "call_only",
							Type:  "function",
							Function: dto.FunctionResponse{
								Name: "lookup",
							},
						},
					},
				},
			},
		},
	}, infoSingle)
	require.Len(t, singleEvents, 2)
	require.Equal(t, "message_start", singleEvents[0].Type)
	require.Equal(t, "content_block_start", singleEvents[1].Type)
	require.Equal(t, 0, *singleEvents[1].Index)
	require.Equal(t, "call_only", singleEvents[1].ContentBlock.Id)
	require.Equal(t, "lookup", singleEvents[1].ContentBlock.Name)
	require.Equal(t, 0, infoSingle.ClaudeConvertInfo.ToolCallMaxIndexOffset)

	// Plain text on first chunk
	infoText := &relaycommon.RelayInfo{
		SendResponseCount: 1,
		ClaudeConvertInfo: &relaycommon.ClaudeConvertInfo{
			LastMessagesType: relaycommon.LastMessageTypeNone,
		},
	}
	delta := dto.ChatCompletionsStreamResponseChoiceDelta{}
	delta.SetContentString("hello")
	textEvents := StreamResponseOpenAI2Claude(&dto.ChatCompletionsStreamResponse{
		Id:    "chatcmpl-text-1",
		Model: "test-model",
		Choices: []dto.ChatCompletionsStreamResponseChoice{
			{
				Index: 0,
				Delta: delta,
			},
		},
	}, infoText)
	require.Len(t, textEvents, 3)
	require.Equal(t, "message_start", textEvents[0].Type)
	require.Equal(t, "content_block_start", textEvents[1].Type)
	require.Equal(t, "text", textEvents[1].ContentBlock.Type)
	require.Equal(t, 0, *textEvents[1].Index)
	require.Equal(t, "content_block_delta", textEvents[2].Type)
	require.Equal(t, "text_delta", textEvents[2].Delta.Type)
	require.Equal(t, "hello", *textEvents[2].Delta.Text)
	require.Equal(t, relaycommon.LastMessageTypeText, infoText.ClaudeConvertInfo.LastMessagesType)

	// Single-chunk parallel tool calls with immediate finish_reason
	infoImmediate := &relaycommon.RelayInfo{
		SendResponseCount: 1,
		ClaudeConvertInfo: &relaycommon.ClaudeConvertInfo{
			LastMessagesType: relaycommon.LastMessageTypeNone,
		},
	}
	finishReason := "tool_calls"
	immediateEvents := StreamResponseOpenAI2Claude(&dto.ChatCompletionsStreamResponse{
		Id:    "chatcmpl-imm-1",
		Model: "test-model",
		Choices: []dto.ChatCompletionsStreamResponseChoice{
			{
				Index:        0,
				FinishReason: &finishReason,
				Delta: dto.ChatCompletionsStreamResponseChoiceDelta{
					ToolCalls: []dto.ToolCallResponse{
						{
							ID:       "call_1",
							Type:     "function",
							Function: dto.FunctionResponse{Name: "a", Arguments: "{}"},
						},
						{
							ID:       "call_2",
							Type:     "function",
							Function: dto.FunctionResponse{Name: "b", Arguments: "{}"},
						},
					},
				},
			},
		},
		Usage: &dto.Usage{PromptTokens: 5, CompletionTokens: 10},
	}, infoImmediate)
	var stopped []int
	for _, ev := range immediateEvents {
		if ev.Type == "content_block_stop" && ev.Index != nil {
			stopped = append(stopped, *ev.Index)
		}
	}
	require.Equal(t, []int{0, 1}, stopped)
	require.Equal(t, common.GetPointer("tool_use"), immediateEvents[len(immediateEvents)-2].Delta.StopReason)
	require.Equal(t, "message_stop", immediateEvents[len(immediateEvents)-1].Type)
}
