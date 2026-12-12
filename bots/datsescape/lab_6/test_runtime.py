import contextlib
import http.client
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch, Mock

from console.bots.datsescape.lab_6 import bot


class RuntimeTests(unittest.TestCase):
    def run_once(self, response=None, late=False, recall=False):
        args=bot.parse_args(['--token','offline','--output','/tmp/offline.jsonl','--once','--no-warm-start'])
        memory=SimpleNamespace(last_sent_paths={'m':[(11,10)]},mouse_roles={},generation=1)
        arena={'roundId':'r','turnNo':1,'nextTurnIn':1.5,'mice':[{'id':'m','position':[10,10]}]}
        command={'roundId':'r','turnNo':1,'mice':[] if recall else [{'id':'m','path':[[11,10]]}]}
        if recall:command['recall']=True
        calls=[];clock=[100.0];acquires=[0]
        def acquire():
            acquires[0]+=1
            if late and acquires[0]==3:clock[0]=101.6
        def request(client,method,path,payload=None):
            calls.append((method,path,payload))
            if path==args.arena_path:return arena,None
            if path=='/api/rounds':return {'rounds':[]},None
            if isinstance(response,Exception):raise response
            return response or {'errors':[]},None
        with patch.object(bot,'MapMemory',return_value=memory), \
             patch.object(bot,'plan_moves_with_paths',return_value=(command,{'m':[[10,10],[11,10]]})), \
             patch.object(bot.KeepAliveClient,'request_json',request), \
             patch.object(bot.RateLimiter,'acquire',side_effect=acquire), \
             patch.object(bot.time,'monotonic',side_effect=lambda:clock[0]), \
             patch.object(bot,'append_jsonl') as append, \
             contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            bot.run_bot(args)
        return command,append.call_args.args[1],memory,[c for c in calls if c[0]=='POST']

    def test_exact_command_and_acceptance_are_logged(self):
        command,frame,memory,posts=self.run_once()
        self.assertEqual(frame['bot_command'],command)
        self.assertTrue(frame['bot_command_accepted'])
        self.assertEqual(frame['bot_command_status'],'accepted')
        self.assertEqual(posts[0][2],command)
        self.assertTrue(memory.last_sent_paths)

    def test_rejected_and_unknown_outcomes_clear_feedback_but_keep_observation(self):
        for response,accepted,status in [({'errors':['command already submitted this turn']},False,'rejected'),
                                         (RuntimeError('HTTP 429: too many requests'),False,'rejected'),
                                         (http.client.RemoteDisconnected('lost response'),None,'unknown')]:
            with self.subTest(status=status):
                _,frame,memory,posts=self.run_once(response)
                self.assertIs(frame['bot_command_accepted'],accepted)
                self.assertEqual(frame['bot_command_status'],status)
                self.assertTrue(frame['bot_command_errors'])
                self.assertEqual(frame['turnNo'],1)
                self.assertFalse(memory.last_sent_paths)
                self.assertEqual(len(posts),1)

    def test_expired_after_rate_limiter_is_logged_without_post(self):
        _,frame,_,posts=self.run_once(late=True)
        self.assertEqual(frame['bot_command_status'],'expired')
        self.assertFalse(frame['bot_command_accepted'])
        self.assertEqual(posts,[])

    def test_recall_is_sent_even_without_mouse_actions(self):
        _,frame,_,posts=self.run_once(recall=True)
        self.assertTrue(posts[0][2]['recall'])
        self.assertTrue(frame['bot_command_accepted'])

    def test_post_is_not_retried_after_ambiguous_network_failure(self):
        for method,expected in [('POST',1),('GET',2)]:
            client=bot.KeepAliveClient('http://localhost','offline')
            connection=Mock();connection.request.side_effect=http.client.RemoteDisconnected('lost response')
            with patch.object(client,'_get_conn',return_value=connection),self.assertRaises(http.client.RemoteDisconnected):
                client.request_json(method,'/api/move',{})
            self.assertEqual(connection.request.call_count,expected)
